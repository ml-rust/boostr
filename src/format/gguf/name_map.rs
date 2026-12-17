//! GGUF to HuggingFace tensor name mapping.
//!
//! GGUF files use short names like `blk.0.attn_q.weight` while HuggingFace
//! models use `model.layers.0.self_attn.q_proj.weight`. This module translates
//! between the two conventions so that `VarMap::from_gguf()` produces tensors
//! with HF-style names that `LoadedModel::load()` expects.
//!
//! Covers: standard transformer (LLaMA), MLA (DeepSeek-V2/V3), MoE,
//! and Mamba2/3 SSM architectures.
//!
//! [`gguf_to_hf_name_for_arch`] adds an architecture-keyed layer table in
//! front of the global one. `qwen35` needs it: the fork reuses `ssm_*`
//! names for Gated DeltaNet tensors whose meaning differs from Mamba2
//! (`ssm_a` holds `-exp(A_log)`, not `A_log`), and adds names the global
//! table has no entry for (`attn_qkv`, `attn_gate`, `ssm_alpha`,
//! `ssm_beta`, `attn_q_norm`, `attn_k_norm`, `post_attention_norm`).

use super::name_table::{GLOBAL_NAMES, LAYER_SUFFIXES, gguf_for, hf_for};

/// Map a GGUF tensor name to its HuggingFace equivalent for `arch`
/// (`general.architecture`).
///
/// `Some("qwen35")` routes `blk.N.*` names through `map_qwen35_layer_suffix`
/// first. `Some("whisper")` and `None` map OpenAI / whisper.cpp `encoder.*`
/// and `decoder.*` names to `model.{encoder,decoder}.*` while passing
/// already-HF-named tensors through unchanged. Every other `arch` is
/// [`gguf_to_hf_name`] unchanged.
pub fn gguf_to_hf_name_for_arch(arch: Option<&str>, name: &str) -> String {
    if arch == Some("qwen35")
        && let Some((layer_num, suffix)) = split_layer_name(name)
        && let Some(hf_suffix) = map_qwen35_layer_suffix(suffix)
    {
        return format!("model.layers.{layer_num}.{hf_suffix}");
    }
    if matches!(arch, Some("whisper") | None)
        && let Some(hf) = map_whisper_name(name)
    {
        return hf;
    }
    gguf_to_hf_name(name)
}

/// Map an OpenAI / whisper.cpp tensor name (`encoder.*` / `decoder.*`) to its
/// HuggingFace `WhisperForConditionalGeneration` equivalent (`model.*`).
///
/// Already-HF-named tensors (`model.encoder.*`, `model.decoder.*`) return
/// `None` so callers pass them through unchanged.
fn map_whisper_name(name: &str) -> Option<String> {
    // Global (non-block) Whisper tensors.
    let global = match name {
        "encoder.conv1.weight" => Some("model.encoder.conv1.weight"),
        "encoder.conv1.bias" => Some("model.encoder.conv1.bias"),
        "encoder.conv2.weight" => Some("model.encoder.conv2.weight"),
        "encoder.conv2.bias" => Some("model.encoder.conv2.bias"),
        "encoder.positional_embedding" => Some("model.encoder.embed_positions.weight"),
        "encoder.ln_post.weight" => Some("model.encoder.layer_norm.weight"),
        "encoder.ln_post.bias" => Some("model.encoder.layer_norm.bias"),
        "decoder.token_embedding.weight" => Some("model.decoder.embed_tokens.weight"),
        "decoder.positional_embedding" => Some("model.decoder.embed_positions.weight"),
        "decoder.ln.weight" => Some("model.decoder.layer_norm.weight"),
        "decoder.ln.bias" => Some("model.decoder.layer_norm.bias"),
        _ => None,
    };
    if let Some(hf) = global {
        return Some(hf.to_string());
    }

    // Encoder blocks: `encoder.blocks.N.<suffix>` -> `model.encoder.layers.N.<hf_suffix>`
    if let Some(rest) = name.strip_prefix("encoder.blocks.") {
        let (layer_num, suffix) = split_numeric_block(rest)?;
        let hf_suffix = map_whisper_block_suffix(suffix, false)?;
        return Some(format!("model.encoder.layers.{layer_num}.{hf_suffix}"));
    }

    // Decoder blocks: `decoder.blocks.N.<suffix>` -> `model.decoder.layers.N.<hf_suffix>`
    if let Some(rest) = name.strip_prefix("decoder.blocks.") {
        let (layer_num, suffix) = split_numeric_block(rest)?;
        let hf_suffix = map_whisper_block_suffix(suffix, true)?;
        return Some(format!("model.decoder.layers.{layer_num}.{hf_suffix}"));
    }

    None
}

/// `N.suffix` -> `(N, suffix)` when `N` is a non-empty ASCII integer.
fn split_numeric_block(rest: &str) -> Option<(&str, &str)> {
    let (layer_num, suffix) = rest.split_once('.')?;
    if layer_num.is_empty() || !layer_num.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((layer_num, suffix))
}

/// Map a Whisper encoder or decoder block suffix from OpenAI / whisper.cpp
/// naming to HuggingFace naming.
fn map_whisper_block_suffix(suffix: &str, is_decoder: bool) -> Option<&'static str> {
    Some(match suffix {
        "attn_ln.weight" => "self_attn_layer_norm.weight",
        "attn_ln.bias" => "self_attn_layer_norm.bias",
        "attn.query.weight" => "self_attn.q_proj.weight",
        "attn.query.bias" => "self_attn.q_proj.bias",
        "attn.key.weight" => "self_attn.k_proj.weight",
        "attn.key.bias" => "self_attn.k_proj.bias",
        "attn.value.weight" => "self_attn.v_proj.weight",
        "attn.value.bias" => "self_attn.v_proj.bias",
        "attn.out.weight" => "self_attn.out_proj.weight",
        "attn.out.bias" => "self_attn.out_proj.bias",
        "mlp_ln.weight" => "final_layer_norm.weight",
        "mlp_ln.bias" => "final_layer_norm.bias",
        "mlp.0.weight" => "fc1.weight",
        "mlp.0.bias" => "fc1.bias",
        "mlp.2.weight" => "fc2.weight",
        "mlp.2.bias" => "fc2.bias",
        "cross_attn_ln.weight" if is_decoder => "encoder_attn_layer_norm.weight",
        "cross_attn_ln.bias" if is_decoder => "encoder_attn_layer_norm.bias",
        "cross_attn.query.weight" if is_decoder => "encoder_attn.q_proj.weight",
        "cross_attn.query.bias" if is_decoder => "encoder_attn.q_proj.bias",
        "cross_attn.key.weight" if is_decoder => "encoder_attn.k_proj.weight",
        "cross_attn.key.bias" if is_decoder => "encoder_attn.k_proj.bias",
        "cross_attn.value.weight" if is_decoder => "encoder_attn.v_proj.weight",
        "cross_attn.value.bias" if is_decoder => "encoder_attn.v_proj.bias",
        "cross_attn.out.weight" if is_decoder => "encoder_attn.out_proj.weight",
        "cross_attn.out.bias" if is_decoder => "encoder_attn.out_proj.bias",
        _ => return None,
    })
}

/// `blk.N.suffix` -> `(N, suffix)`. `None` for any other shape.
fn split_layer_name(name: &str) -> Option<(&str, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let dot_pos = rest.find('.')?;
    Some((&rest[..dot_pos], &rest[dot_pos + 1..]))
}

/// `qwen35` layer suffixes. GDN mixer tensors live under `linear_attn.`,
/// full-attention tensors under `self_attn.`, matching the HF
/// `Qwen3_5` module names the loader reads.
fn map_qwen35_layer_suffix(suffix: &str) -> Option<&'static str> {
    Some(match suffix {
        // Gated DeltaNet mixer
        "attn_qkv.weight" => "linear_attn.in_proj_qkv.weight",
        "attn_gate.weight" => "linear_attn.in_proj_z.weight",
        "ssm_conv1d.weight" => "linear_attn.conv1d.weight",
        "ssm_alpha.weight" => "linear_attn.alpha_proj.weight",
        "ssm_beta.weight" => "linear_attn.beta_proj.weight",
        "ssm_a" => "linear_attn.a_neg_exp",
        "ssm_dt.bias" => "linear_attn.dt_bias",
        "ssm_norm.weight" => "linear_attn.norm.weight",
        "ssm_out.weight" => "linear_attn.out_proj.weight",

        // Gated full attention
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "attn_q_norm.weight" => "self_attn.q_norm.weight",
        "attn_k_norm.weight" => "self_attn.k_norm.weight",

        // Norms and FFN
        "attn_norm.weight" => "input_layernorm.weight",
        "post_attention_norm.weight" => "post_attention_layernorm.weight",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",

        _ => return None,
    })
}

/// Map a GGUF tensor name to its HuggingFace equivalent.
///
/// Unrecognized names are returned unchanged.
pub fn gguf_to_hf_name(name: &str) -> String {
    // Global (non-layer) tensors
    if let Some(hf) = hf_for(GLOBAL_NAMES, name) {
        return hf.to_string();
    }

    // Layer tensors: blk.N.suffix -> model.layers.N.hf_suffix
    if let Some((layer_num, suffix)) = split_layer_name(name) {
        if let Some(hf_suffix) = map_layer_suffix(suffix) {
            return format!("model.layers.{layer_num}.{hf_suffix}");
        }

        // MoE expert tensors: ffn_{gate,up,down}.{expert_id}.weight
        if let Some(hf_suffix) = map_moe_expert(suffix) {
            return format!("model.layers.{layer_num}.{hf_suffix}");
        }
    }

    name.to_string()
}

/// Map a GGUF layer suffix to its HuggingFace equivalent.
fn map_layer_suffix(suffix: &str) -> Option<&'static str> {
    hf_for(LAYER_SUFFIXES, suffix)
}

/// Map a HuggingFace tensor name to llama.cpp's GGUF name.
///
/// `None` for a name outside the shared table, so a caller can tell an
/// unmapped tensor from a mapped one. MoE expert tensors answer `None`:
/// llama.cpp merges them into one 3-D tensor per projection.
pub fn hf_to_gguf_name(name: &str) -> Option<String> {
    if let Some(gguf) = gguf_for(GLOBAL_NAMES, name) {
        return Some(gguf.to_string());
    }
    let rest = name.strip_prefix("model.layers.")?;
    let (layer_num, suffix) = rest.split_once('.')?;
    if layer_num.is_empty() || !layer_num.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let gguf_suffix = gguf_for(LAYER_SUFFIXES, suffix)?;
    Some(format!("blk.{layer_num}.{gguf_suffix}"))
}

/// Map a GGUF MoE expert tensor name to its HuggingFace equivalent.
///
/// GGUF uses `blk.N.ffn_gate.E.weight` while HF uses
/// `model.layers.N.moe.experts.E.gate_proj.weight`.
///
/// Returns `None` if the name doesn't match the MoE expert pattern.
pub(crate) fn map_moe_expert(suffix: &str) -> Option<String> {
    // Pattern: ffn_{gate,up,down}.{expert_id}.weight
    let (prefix, rest) = suffix.split_once('.')?;
    let (expert_id, weight_suffix) = rest.split_once('.')?;

    // Validate expert_id is numeric
    if !expert_id.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }

    let proj = match prefix {
        "ffn_gate" => "gate_proj",
        "ffn_up" => "up_proj",
        "ffn_down" => "down_proj",
        _ => return None,
    };

    Some(format!(
        "block_sparse_moe.experts.{expert_id}.{proj}.{weight_suffix}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_global_mappings() {
        assert_eq!(
            gguf_to_hf_name("token_embd.weight"),
            "model.embed_tokens.weight"
        );
        assert_eq!(gguf_to_hf_name("output_norm.weight"), "model.norm.weight");
        assert_eq!(gguf_to_hf_name("output.weight"), "lm_head.weight");
    }

    /// Every pair in the shared table maps back to where it started.
    #[test]
    fn hf_to_gguf_inverts_gguf_to_hf() {
        for gguf in [
            "token_embd.weight",
            "output_norm.weight",
            "output.weight",
            "blk.0.attn_q.weight",
            "blk.15.attn_k.bias",
            "blk.3.attn_q_norm.weight",
            "blk.7.ffn_down.weight",
            "blk.2.ffn_norm.weight",
        ] {
            let hf = gguf_to_hf_name(gguf);
            assert_eq!(hf_to_gguf_name(&hf).as_deref(), Some(gguf), "{hf}");
        }
        assert_eq!(hf_to_gguf_name("model.layers.x.mlp.up_proj.weight"), None);
        assert_eq!(hf_to_gguf_name("model.rotary_emb.inv_freq"), None);
        assert_eq!(
            hf_to_gguf_name("model.layers.0.block_sparse_moe.experts.0.w1.weight"),
            None
        );
    }

    #[test]
    fn test_standard_attention() {
        assert_eq!(
            gguf_to_hf_name("blk.0.attn_q.weight"),
            "model.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(
            gguf_to_hf_name("blk.31.attn_output.weight"),
            "model.layers.31.self_attn.o_proj.weight"
        );
    }

    #[test]
    fn test_attention_biases() {
        assert_eq!(
            gguf_to_hf_name("blk.0.attn_q.bias"),
            "model.layers.0.self_attn.q_proj.bias"
        );
    }

    #[test]
    fn test_mla_mappings() {
        assert_eq!(
            gguf_to_hf_name("blk.0.attn_q_a.weight"),
            "model.layers.0.self_attn.q_a_proj.weight"
        );
        assert_eq!(
            gguf_to_hf_name("blk.0.attn_q_a_norm.weight"),
            "model.layers.0.self_attn.q_a_layernorm.weight"
        );
        assert_eq!(
            gguf_to_hf_name("blk.0.attn_q_b.weight"),
            "model.layers.0.self_attn.q_b_proj.weight"
        );
        assert_eq!(
            gguf_to_hf_name("blk.0.attn_kv_a.weight"),
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight"
        );
        assert_eq!(
            gguf_to_hf_name("blk.0.attn_kv_a_norm.weight"),
            "model.layers.0.self_attn.kv_a_layernorm.weight"
        );
        assert_eq!(
            gguf_to_hf_name("blk.0.attn_kv_b.weight"),
            "model.layers.0.self_attn.kv_b_proj.weight"
        );
    }

    #[test]
    fn test_mlp_mappings() {
        assert_eq!(
            gguf_to_hf_name("blk.5.ffn_gate.weight"),
            "model.layers.5.mlp.gate_proj.weight"
        );
        assert_eq!(
            gguf_to_hf_name("blk.5.ffn_down.weight"),
            "model.layers.5.mlp.down_proj.weight"
        );
    }

    #[test]
    fn test_moe_router() {
        assert_eq!(
            gguf_to_hf_name("blk.0.ffn_gate_inp.weight"),
            "model.layers.0.block_sparse_moe.gate.weight"
        );
    }

    #[test]
    fn test_moe_shared_expert() {
        assert_eq!(
            gguf_to_hf_name("blk.0.ffn_gate_shexp.weight"),
            "model.layers.0.block_sparse_moe.shared_expert.gate_proj.weight"
        );
        assert_eq!(
            gguf_to_hf_name("blk.0.ffn_up_shexp.weight"),
            "model.layers.0.block_sparse_moe.shared_expert.up_proj.weight"
        );
    }

    #[test]
    fn test_moe_experts() {
        assert_eq!(
            map_moe_expert("ffn_gate.0.weight"),
            Some("block_sparse_moe.experts.0.gate_proj.weight".to_string())
        );
        assert_eq!(
            map_moe_expert("ffn_up.7.weight"),
            Some("block_sparse_moe.experts.7.up_proj.weight".to_string())
        );
        assert_eq!(
            map_moe_expert("ffn_down.63.weight"),
            Some("block_sparse_moe.experts.63.down_proj.weight".to_string())
        );
        assert_eq!(map_moe_expert("ffn_norm.weight"), None);
        assert_eq!(map_moe_expert("ffn_gate.abc.weight"), None);
    }

    #[test]
    fn test_layer_norms() {
        assert_eq!(
            gguf_to_hf_name("blk.5.attn_norm.weight"),
            "model.layers.5.input_layernorm.weight"
        );
        assert_eq!(
            gguf_to_hf_name("blk.5.ffn_norm.weight"),
            "model.layers.5.post_attention_layernorm.weight"
        );
    }

    #[test]
    fn test_mamba2_mappings() {
        assert_eq!(
            gguf_to_hf_name("blk.0.ssm_in.weight"),
            "model.layers.0.mamba2.mixer.in_proj.weight"
        );
        assert_eq!(
            gguf_to_hf_name("blk.0.ssm_out.weight"),
            "model.layers.0.mamba2.mixer.out_proj.weight"
        );
        assert_eq!(
            gguf_to_hf_name("blk.0.ssm_conv1d.weight"),
            "model.layers.0.mamba2.mixer.conv1d.weight"
        );
        assert_eq!(
            gguf_to_hf_name("blk.0.ssm_conv1d.bias"),
            "model.layers.0.mamba2.mixer.conv1d.bias"
        );
        assert_eq!(
            gguf_to_hf_name("blk.0.ssm_a"),
            "model.layers.0.mamba2.mixer.A_log"
        );
        assert_eq!(
            gguf_to_hf_name("blk.0.ssm_dt.bias"),
            "model.layers.0.mamba2.mixer.dt_bias"
        );
        assert_eq!(
            gguf_to_hf_name("blk.0.ssm_d"),
            "model.layers.0.mamba2.mixer.D"
        );
        assert_eq!(
            gguf_to_hf_name("blk.0.ssm_norm.weight"),
            "model.layers.0.mamba2.mixer.norm.weight"
        );
    }

    #[test]
    fn qwen35_maps_gdn_layer_names() {
        let arch = Some("qwen35");
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "blk.0.attn_qkv.weight"),
            "model.layers.0.linear_attn.in_proj_qkv.weight"
        );
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "blk.0.attn_gate.weight"),
            "model.layers.0.linear_attn.in_proj_z.weight"
        );
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "blk.0.ssm_conv1d.weight"),
            "model.layers.0.linear_attn.conv1d.weight"
        );
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "blk.0.ssm_alpha.weight"),
            "model.layers.0.linear_attn.alpha_proj.weight"
        );
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "blk.0.ssm_beta.weight"),
            "model.layers.0.linear_attn.beta_proj.weight"
        );
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "blk.0.ssm_a"),
            "model.layers.0.linear_attn.a_neg_exp"
        );
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "blk.0.ssm_dt.bias"),
            "model.layers.0.linear_attn.dt_bias"
        );
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "blk.0.ssm_norm.weight"),
            "model.layers.0.linear_attn.norm.weight"
        );
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "blk.62.ssm_out.weight"),
            "model.layers.62.linear_attn.out_proj.weight"
        );
    }

    #[test]
    fn qwen35_maps_attention_norm_and_ffn_names() {
        let arch = Some("qwen35");
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "blk.3.attn_q.weight"),
            "model.layers.3.self_attn.q_proj.weight"
        );
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "blk.3.attn_q_norm.weight"),
            "model.layers.3.self_attn.q_norm.weight"
        );
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "blk.3.attn_k_norm.weight"),
            "model.layers.3.self_attn.k_norm.weight"
        );
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "blk.3.attn_output.weight"),
            "model.layers.3.self_attn.o_proj.weight"
        );
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "blk.3.attn_norm.weight"),
            "model.layers.3.input_layernorm.weight"
        );
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "blk.3.post_attention_norm.weight"),
            "model.layers.3.post_attention_layernorm.weight"
        );
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "blk.3.ffn_down.weight"),
            "model.layers.3.mlp.down_proj.weight"
        );
    }

    #[test]
    fn qwen35_keeps_globals_and_passes_unknown_through() {
        let arch = Some("qwen35");
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "token_embd.weight"),
            "model.embed_tokens.weight"
        );
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "output_norm.weight"),
            "model.norm.weight"
        );
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "output.weight"),
            "lm_head.weight"
        );
        assert_eq!(
            gguf_to_hf_name_for_arch(arch, "blk.0.unknown_suffix.weight"),
            "blk.0.unknown_suffix.weight"
        );
    }

    #[test]
    fn other_archs_use_the_global_table() {
        for arch in [None, Some("llama"), Some("mamba2")] {
            assert_eq!(
                gguf_to_hf_name_for_arch(arch, "blk.0.ssm_a"),
                "model.layers.0.mamba2.mixer.A_log"
            );
            assert_eq!(
                gguf_to_hf_name_for_arch(arch, "blk.0.attn_qkv.weight"),
                "blk.0.attn_qkv.weight"
            );
        }
    }

    #[test]
    fn test_unknown_passthrough() {
        assert_eq!(
            gguf_to_hf_name("some.unknown.tensor"),
            "some.unknown.tensor"
        );
        assert_eq!(
            gguf_to_hf_name("blk.0.unknown_suffix.weight"),
            "blk.0.unknown_suffix.weight"
        );
    }

    #[test]
    fn whisper_maps_global_and_block_names_for_whisper_and_none_arch() {
        let cases = [
            // Encoder globals
            ("encoder.conv1.weight", "model.encoder.conv1.weight"),
            ("encoder.conv1.bias", "model.encoder.conv1.bias"),
            ("encoder.conv2.weight", "model.encoder.conv2.weight"),
            ("encoder.conv2.bias", "model.encoder.conv2.bias"),
            (
                "encoder.positional_embedding",
                "model.encoder.embed_positions.weight",
            ),
            ("encoder.ln_post.weight", "model.encoder.layer_norm.weight"),
            ("encoder.ln_post.bias", "model.encoder.layer_norm.bias"),
            // Encoder block
            (
                "encoder.blocks.0.attn_ln.weight",
                "model.encoder.layers.0.self_attn_layer_norm.weight",
            ),
            (
                "encoder.blocks.0.attn_ln.bias",
                "model.encoder.layers.0.self_attn_layer_norm.bias",
            ),
            (
                "encoder.blocks.3.attn.query.weight",
                "model.encoder.layers.3.self_attn.q_proj.weight",
            ),
            (
                "encoder.blocks.3.attn.query.bias",
                "model.encoder.layers.3.self_attn.q_proj.bias",
            ),
            (
                "encoder.blocks.3.attn.key.weight",
                "model.encoder.layers.3.self_attn.k_proj.weight",
            ),
            (
                "encoder.blocks.3.attn.value.weight",
                "model.encoder.layers.3.self_attn.v_proj.weight",
            ),
            (
                "encoder.blocks.3.attn.value.bias",
                "model.encoder.layers.3.self_attn.v_proj.bias",
            ),
            (
                "encoder.blocks.3.attn.out.weight",
                "model.encoder.layers.3.self_attn.out_proj.weight",
            ),
            (
                "encoder.blocks.3.attn.out.bias",
                "model.encoder.layers.3.self_attn.out_proj.bias",
            ),
            (
                "encoder.blocks.3.mlp_ln.weight",
                "model.encoder.layers.3.final_layer_norm.weight",
            ),
            (
                "encoder.blocks.3.mlp_ln.bias",
                "model.encoder.layers.3.final_layer_norm.bias",
            ),
            (
                "encoder.blocks.3.mlp.0.weight",
                "model.encoder.layers.3.fc1.weight",
            ),
            (
                "encoder.blocks.3.mlp.0.bias",
                "model.encoder.layers.3.fc1.bias",
            ),
            (
                "encoder.blocks.3.mlp.2.weight",
                "model.encoder.layers.3.fc2.weight",
            ),
            (
                "encoder.blocks.3.mlp.2.bias",
                "model.encoder.layers.3.fc2.bias",
            ),
            // Decoder globals
            (
                "decoder.token_embedding.weight",
                "model.decoder.embed_tokens.weight",
            ),
            (
                "decoder.positional_embedding",
                "model.decoder.embed_positions.weight",
            ),
            ("decoder.ln.weight", "model.decoder.layer_norm.weight"),
            ("decoder.ln.bias", "model.decoder.layer_norm.bias"),
            // Decoder block (self + cross + mlp)
            (
                "decoder.blocks.1.attn_ln.weight",
                "model.decoder.layers.1.self_attn_layer_norm.weight",
            ),
            (
                "decoder.blocks.1.attn.query.weight",
                "model.decoder.layers.1.self_attn.q_proj.weight",
            ),
            (
                "decoder.blocks.1.attn.key.weight",
                "model.decoder.layers.1.self_attn.k_proj.weight",
            ),
            (
                "decoder.blocks.1.attn.value.weight",
                "model.decoder.layers.1.self_attn.v_proj.weight",
            ),
            (
                "decoder.blocks.1.attn.out.weight",
                "model.decoder.layers.1.self_attn.out_proj.weight",
            ),
            (
                "decoder.blocks.1.cross_attn_ln.weight",
                "model.decoder.layers.1.encoder_attn_layer_norm.weight",
            ),
            (
                "decoder.blocks.1.cross_attn_ln.bias",
                "model.decoder.layers.1.encoder_attn_layer_norm.bias",
            ),
            (
                "decoder.blocks.1.cross_attn.query.weight",
                "model.decoder.layers.1.encoder_attn.q_proj.weight",
            ),
            (
                "decoder.blocks.1.cross_attn.query.bias",
                "model.decoder.layers.1.encoder_attn.q_proj.bias",
            ),
            (
                "decoder.blocks.1.cross_attn.key.weight",
                "model.decoder.layers.1.encoder_attn.k_proj.weight",
            ),
            (
                "decoder.blocks.1.cross_attn.value.weight",
                "model.decoder.layers.1.encoder_attn.v_proj.weight",
            ),
            (
                "decoder.blocks.1.cross_attn.value.bias",
                "model.decoder.layers.1.encoder_attn.v_proj.bias",
            ),
            (
                "decoder.blocks.1.cross_attn.out.weight",
                "model.decoder.layers.1.encoder_attn.out_proj.weight",
            ),
            (
                "decoder.blocks.1.cross_attn.out.bias",
                "model.decoder.layers.1.encoder_attn.out_proj.bias",
            ),
            (
                "decoder.blocks.1.mlp_ln.weight",
                "model.decoder.layers.1.final_layer_norm.weight",
            ),
            (
                "decoder.blocks.1.mlp.0.weight",
                "model.decoder.layers.1.fc1.weight",
            ),
            (
                "decoder.blocks.1.mlp.2.weight",
                "model.decoder.layers.1.fc2.weight",
            ),
        ];

        for arch in [Some("whisper"), None] {
            for (gguf, expected_hf) in cases {
                assert_eq!(
                    gguf_to_hf_name_for_arch(arch, gguf),
                    expected_hf,
                    "arch={arch:?} name={gguf}"
                );
            }
        }
    }

    #[test]
    fn whisper_passes_hf_names_and_non_whisper_archs_through() {
        let hf_names = [
            "model.encoder.conv1.weight",
            "model.encoder.layers.0.self_attn.q_proj.weight",
            "model.decoder.embed_tokens.weight",
            "model.decoder.layers.2.encoder_attn.v_proj.bias",
        ];
        for arch in [Some("whisper"), None] {
            for name in hf_names {
                assert_eq!(gguf_to_hf_name_for_arch(arch, name), name);
            }
            // Encoder blocks have no cross-attention; non-numeric block indices pass through.
            assert_eq!(
                gguf_to_hf_name_for_arch(arch, "encoder.blocks.0.cross_attn.query.weight"),
                "encoder.blocks.0.cross_attn.query.weight"
            );
            assert_eq!(
                gguf_to_hf_name_for_arch(arch, "encoder.blocks.x.attn_ln.weight"),
                "encoder.blocks.x.attn_ln.weight"
            );
        }
        // Non-whisper architectures do not rewrite encoder.*/decoder.* names.
        assert_eq!(
            gguf_to_hf_name_for_arch(Some("llama"), "encoder.conv1.weight"),
            "encoder.conv1.weight"
        );
    }
}
