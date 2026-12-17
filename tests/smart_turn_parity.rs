//! End-to-end tests and optional fixture parity for Smart Turn v3.
//!
//! Runs a synthetic `SmartTurnFeatureExtractor` -> `SmartTurn` pipeline without
//! external weights, and checks local checkpoint parity when `SMART_TURN_WEIGHTS`
//! (and optionally `SMART_TURN_FIXTURE`) or `BOOSTR_MODELS_DIR` is set.

use boostr::DType;
use boostr::model::audio::smart_turn::{
    SMART_TURN_SAMPLE_RATE, SmartTurn, SmartTurnConfig, SmartTurnFeatureExtractor,
};
use boostr::nn::{VarBuilder, VarMap};
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use numr::tensor::Tensor;

mod common;
use common::{cpu_setup, model_fixture, skip_notice};

fn det_f32(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as u32).wrapping_add(seed).wrapping_mul(2_654_435_761);
            ((x >> 8) as f32 / u32::MAX as f32 - 0.5) * 0.2
        })
        .collect()
}

fn synthetic_v3_varmap(device: &CpuDevice) -> VarMap<CpuRuntime> {
    let cfg = SmartTurnConfig::v3_default();
    let mut map = VarMap::<CpuRuntime>::new();
    let mut seed = 11u32;

    let mut push = |name: String, shape: &[usize], val_override: Option<f32>| {
        let n: usize = shape.iter().product();
        let data = match val_override {
            Some(v) => vec![v; n],
            None => {
                seed = seed.wrapping_add(29);
                det_f32(n, seed)
            }
        };
        let t = Tensor::<CpuRuntime>::from_slice(&data, shape, device).expect("tensor");
        map.insert(name, t);
    };

    push(
        "encoder.conv1.weight".into(),
        &[cfg.d_model, cfg.num_mel_bins, 3],
        None,
    );
    push("encoder.conv1.bias".into(), &[cfg.d_model], None);
    push(
        "encoder.conv2.weight".into(),
        &[cfg.d_model, cfg.d_model, 3],
        None,
    );
    push("encoder.conv2.bias".into(), &[cfg.d_model], None);
    push(
        "encoder.embed_positions.weight".into(),
        &[cfg.max_source_positions, cfg.d_model],
        None,
    );
    for i in 0..cfg.num_layers {
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            push(
                format!("encoder.layers.{i}.self_attn.{proj}.weight"),
                &[cfg.d_model, cfg.d_model],
                None,
            );
            push(
                format!("encoder.layers.{i}.self_attn.{proj}.bias"),
                &[cfg.d_model],
                None,
            );
        }
        push(
            format!("encoder.layers.{i}.self_attn_layer_norm.weight"),
            &[cfg.d_model],
            Some(1.0),
        );
        push(
            format!("encoder.layers.{i}.self_attn_layer_norm.bias"),
            &[cfg.d_model],
            Some(0.0),
        );
        push(
            format!("encoder.layers.{i}.fc1.weight"),
            &[cfg.ffn_dim, cfg.d_model],
            None,
        );
        push(format!("encoder.layers.{i}.fc1.bias"), &[cfg.ffn_dim], None);
        push(
            format!("encoder.layers.{i}.fc2.weight"),
            &[cfg.d_model, cfg.ffn_dim],
            None,
        );
        push(format!("encoder.layers.{i}.fc2.bias"), &[cfg.d_model], None);
        push(
            format!("encoder.layers.{i}.final_layer_norm.weight"),
            &[cfg.d_model],
            Some(1.0),
        );
        push(
            format!("encoder.layers.{i}.final_layer_norm.bias"),
            &[cfg.d_model],
            Some(0.0),
        );
    }
    push(
        "encoder.layer_norm.weight".into(),
        &[cfg.d_model],
        Some(1.0),
    );
    push("encoder.layer_norm.bias".into(), &[cfg.d_model], Some(0.0));

    push(
        "pool_attention.0.weight".into(),
        &[cfg.pool_hidden_dim, cfg.d_model],
        None,
    );
    push("pool_attention.0.bias".into(), &[cfg.pool_hidden_dim], None);
    push(
        "pool_attention.2.weight".into(),
        &[1, cfg.pool_hidden_dim],
        None,
    );
    push("pool_attention.2.bias".into(), &[1], None);

    push(
        "classifier.0.weight".into(),
        &[cfg.classifier_hidden_1, cfg.d_model],
        None,
    );
    push("classifier.0.bias".into(), &[cfg.classifier_hidden_1], None);
    push(
        "classifier.1.weight".into(),
        &[cfg.classifier_hidden_1],
        Some(1.0),
    );
    push(
        "classifier.1.bias".into(),
        &[cfg.classifier_hidden_1],
        Some(0.0),
    );
    push(
        "classifier.4.weight".into(),
        &[cfg.classifier_hidden_2, cfg.classifier_hidden_1],
        None,
    );
    push("classifier.4.bias".into(), &[cfg.classifier_hidden_2], None);
    push(
        "classifier.6.weight".into(),
        &[1, cfg.classifier_hidden_2],
        None,
    );
    push("classifier.6.bias".into(), &[1], None);

    map
}

#[test]
fn synthetic_feature_extractor_to_smart_turn_end_to_end() {
    let (client, device) = cpu_setup();
    let cfg = SmartTurnConfig::v3_default();
    let mut map = synthetic_v3_varmap(&device);
    let mut vb = VarBuilder::new(&mut map, &device);
    let model = SmartTurn::from_varbuilder(&mut vb, &cfg).expect("build synthetic smart turn");
    let extractor = SmartTurnFeatureExtractor::new().expect("build feature extractor");

    let speech_like: Vec<f32> = (0..(SMART_TURN_SAMPLE_RATE as usize * 3))
        .map(|i| {
            let t = i as f32 / SMART_TURN_SAMPLE_RATE as f32;
            (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.4
        })
        .collect();
    let mel = extractor
        .extract_tensor::<CpuRuntime>(&speech_like, &device)
        .expect("extract mel tensor");
    assert_eq!(mel.shape(), &[1, 80, 800]);

    let probs = model.forward_mel(&client, &mel).expect("forward_mel");
    assert_eq!(probs.shape(), &[1, 1]);

    let p1 = model.predict_probability(&client, &mel).expect("predict 1");
    let p2 = model.predict_probability(&client, &mel).expect("predict 2");
    assert!((0.0..=1.0).contains(&p1), "probability out of range: {p1}");
    assert_eq!(p1, p2);
}

#[test]
fn smart_turn_checkpoint_and_optional_fixture_parity() {
    let Some(weights_path) = model_fixture("SMART_TURN_WEIGHTS", "smart-turn/model.safetensors")
    else {
        skip_notice("smart turn weights", "SMART_TURN_WEIGHTS");
        return;
    };

    let (client, device) = cpu_setup();
    let model = SmartTurn::<CpuRuntime>::from_safetensors_with_dtype(
        &weights_path,
        &device,
        &client,
        DType::F32,
    )
    .expect("load smart turn checkpoint");
    let extractor = SmartTurnFeatureExtractor::new().expect("feature extractor");

    if let Some(fixture_path) = model_fixture(
        "SMART_TURN_FIXTURE",
        "smart-turn/smart_turn_fixture.safetensors",
    ) {
        let map =
            VarMap::<CpuRuntime>::from_safetensors(&fixture_path, &device).expect("load fixture");
        let audio = map
            .get_tensor("input")
            .expect("fixture input")
            .to_vec::<f32>();
        let expected_prob = map
            .get_tensor("prob")
            .expect("fixture prob")
            .to_vec::<f32>()[0];
        let mel = extractor
            .extract_tensor::<CpuRuntime>(&audio, &device)
            .expect("extract mel");
        let actual_prob = model
            .predict_probability(&client, &mel)
            .expect("predict_probability");
        assert!(
            (actual_prob - expected_prob).abs() < 1e-4,
            "probability mismatch: ours {actual_prob} vs reference {expected_prob}"
        );
    } else {
        let silence = vec![0.0f32; SMART_TURN_SAMPLE_RATE as usize];
        let mel = extractor
            .extract_tensor::<CpuRuntime>(&silence, &device)
            .expect("extract mel");
        let prob = model
            .predict_probability(&client, &mel)
            .expect("predict_probability");
        assert!(
            (0.0..=1.0).contains(&prob),
            "probability out of range: {prob}"
        );
    }
}
