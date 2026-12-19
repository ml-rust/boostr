//! CPU micro-benchmark and retrieval quality probe for `EmbeddingPipeline`.
//!
//! Measures single-goal encode + cached 40-candidate cosine scoring latency
//! (P50/P95/P99 ms) and Recall@1, MRR, and false-act rate on a labeled
//! synthetic GUI-command dataset.
//!
//! Usage:
//!   cargo run --release --example encoder_retrieval_bench -- \
//!     --model /path/to/model.gguf \
//!     --pooling cls \
//!     --query-prefix "Represent this sentence for searching relevant passages: " \
//!     --threshold 0.70 \
//!     --iters 50
//!
//! Or benchmark a static embedding directory (`model.safetensors` + `tokenizer.json`):
//!   cargo run --release --example encoder_retrieval_bench -- \
//!     --static-dir /path/to/potion-retrieval-32M \
//!     --threshold 0.50 \
//!     --iters 50

use boostr::format::Gguf;
use boostr::model::encoder::{EmbedPrefixes, EmbeddingPipeline, Pooling, StaticEmbeddingPipeline};
use numr::runtime::Runtime;
use numr::runtime::cpu::CpuRuntime;
use std::path::PathBuf;
use std::time::Instant;

const CANDIDATES: [&str; 40] = [
    "button: Save changes",
    "button: Cancel dialog",
    "button: Submit form",
    "button: Delete account",
    "button: Upload file",
    "button: Download report",
    "button: Sign in",
    "button: Sign out",
    "button: Create new project",
    "button: Close window",
    "button: Minimize window",
    "button: Copy link",
    "button: Paste text",
    "button: Undo last edit",
    "button: Redo edit",
    "button: Refresh page",
    "button: Print document",
    "button: Export CSV",
    "button: Import settings",
    "button: Reset filters",
    "link: Account settings",
    "link: Billing history",
    "link: Documentation",
    "link: Keyboard shortcuts",
    "link: Privacy policy",
    "textbox: Search messages",
    "textbox: Email address",
    "textbox: Password",
    "textbox: First name",
    "textbox: Last name",
    "checkbox: Remember me",
    "checkbox: Enable notifications",
    "checkbox: Dark mode",
    "menu: File",
    "menu: Edit",
    "menu: View",
    "tab: Overview",
    "tab: Activity",
    "tab: Security",
    "tab: Integrations",
];

struct EvalCase {
    kind: &'static str,
    query: &'static str,
    /// Expected candidate index, or `None` for out-of-domain abstain negatives.
    expected: Option<usize>,
}

const EVAL_CASES: [EvalCase; 16] = [
    // Exact matches
    EvalCase {
        kind: "exact",
        query: "Save changes",
        expected: Some(0),
    },
    EvalCase {
        kind: "exact",
        query: "Download report",
        expected: Some(5),
    },
    EvalCase {
        kind: "exact",
        query: "Export CSV",
        expected: Some(17),
    },
    EvalCase {
        kind: "exact",
        query: "Dark mode",
        expected: Some(32),
    },
    // Paraphrases
    EvalCase {
        kind: "paraphrase",
        query: "log out of my profile",
        expected: Some(7),
    },
    EvalCase {
        kind: "paraphrase",
        query: "revert the previous change",
        expected: Some(13),
    },
    EvalCase {
        kind: "paraphrase",
        query: "open my invoice list",
        expected: Some(21),
    },
    EvalCase {
        kind: "paraphrase",
        query: "turn on alerts",
        expected: Some(31),
    },
    // Role-ambiguous cases
    EvalCase {
        kind: "role_ambiguous",
        query: "go to security tab",
        expected: Some(38),
    },
    EvalCase {
        kind: "role_ambiguous",
        query: "type in the search box",
        expected: Some(25),
    },
    EvalCase {
        kind: "role_ambiguous",
        query: "click the file menu",
        expected: Some(33),
    },
    EvalCase {
        kind: "role_ambiguous",
        query: "enter my password",
        expected: Some(27),
    },
    // Abstain / out-of-domain negatives
    EvalCase {
        kind: "abstain",
        query: "explain quantum entanglement",
        expected: None,
    },
    EvalCase {
        kind: "abstain",
        query: "book a flight to Tokyo",
        expected: None,
    },
    EvalCase {
        kind: "abstain",
        query: "write a haiku about rain",
        expected: None,
    },
    EvalCase {
        kind: "abstain",
        query: "what is the weather tomorrow",
        expected: None,
    },
];

enum ModelSource {
    Gguf(PathBuf),
    StaticDir(PathBuf),
}

enum BenchEmbedder {
    Encoder(Box<EmbeddingPipeline<CpuRuntime>>),
    Static(Box<StaticEmbeddingPipeline<CpuRuntime>>),
}

impl BenchEmbedder {
    fn embed_query(
        &self,
        client: &numr::runtime::cpu::CpuClient,
        query: &str,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        match self {
            Self::Encoder(p) => Ok(p.embed_query(client, query)?),
            Self::Static(p) => Ok(p.embed_query(client, query)?),
        }
    }

    fn embed_passages(
        &self,
        client: &numr::runtime::cpu::CpuClient,
        passages: &[&str],
    ) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
        match self {
            Self::Encoder(p) => Ok(p.embed_passages(client, passages)?),
            Self::Static(p) => Ok(p.embed_passages(client, passages)?),
        }
    }
}

struct Args {
    source: ModelSource,
    query_prefix: Option<String>,
    pooling: Option<Pooling>,
    threshold: f32,
    iters: usize,
}

fn parse_pooling(raw: &str) -> Result<Pooling, Box<dyn std::error::Error>> {
    match raw.to_ascii_lowercase().as_str() {
        "mean" => Ok(Pooling::Mean),
        "cls" => Ok(Pooling::Cls),
        "last" => Ok(Pooling::Last),
        other => Err(format!("invalid --pooling value '{other}'; use mean, cls, or last").into()),
    }
}

fn parse_args() -> Result<Args, Box<dyn std::error::Error>> {
    let mut model: Option<PathBuf> = None;
    let mut static_dir: Option<PathBuf> = None;
    let mut query_prefix: Option<String> = None;
    let mut pooling: Option<Pooling> = None;
    let mut threshold: f32 = 0.70;
    let mut iters: usize = 50;

    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--model" => {
                let val = args.next().ok_or("missing value for --model")?;
                model = Some(PathBuf::from(val));
            }
            "--static-dir" => {
                let val = args.next().ok_or("missing value for --static-dir")?;
                static_dir = Some(PathBuf::from(val));
            }
            "--query-prefix" => {
                let val = args.next().ok_or("missing value for --query-prefix")?;
                query_prefix = Some(val);
            }
            "--pooling" => {
                let val = args.next().ok_or("missing value for --pooling")?;
                pooling = Some(parse_pooling(&val)?);
            }
            "--threshold" => {
                let val = args.next().ok_or("missing value for --threshold")?;
                threshold = val.parse()?;
            }
            "--iters" => {
                let val = args.next().ok_or("missing value for --iters")?;
                iters = val.parse()?;
                if iters == 0 {
                    return Err("--iters must be >= 1".into());
                }
            }
            other => {
                return Err(format!("unknown argument '{other}'").into());
            }
        }
    }

    let source = match (model, static_dir) {
        (Some(_), Some(_)) => {
            return Err("cannot specify both --model and --static-dir".into());
        }
        (Some(path), None) => ModelSource::Gguf(path),
        (None, Some(dir)) => ModelSource::StaticDir(dir),
        (None, None) => {
            let env_path = std::env::var_os("BOOSTR_MODELS_DIR")
                .map(PathBuf::from)
                .ok_or("missing --model <path.gguf> or --static-dir <dir> (or BOOSTR_MODELS_DIR env var)")?;
            ModelSource::Gguf(env_path)
        }
    };

    Ok(Args {
        source,
        query_prefix,
        pooling,
        threshold,
        iters,
    })
}

fn l2_normalize_in_place(vec: &mut [f32]) {
    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm == 0.0 || !norm.is_finite() {
        vec.fill(0.0);
        return;
    }
    for v in vec {
        *v /= norm;
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn percentile_ms(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args()?;
    let device = <CpuRuntime as Runtime>::Device::default();
    let client = CpuRuntime::default_client(&device);

    let pipeline = match &args.source {
        ModelSource::Gguf(model_path) => {
            let mut gguf = Gguf::open(model_path)?;
            let mut p = EmbeddingPipeline::<CpuRuntime>::from_gguf(&mut gguf, device)?;
            if let Some(pooling) = args.pooling {
                p = p.with_pooling(pooling);
            }
            if let Some(prefix) = &args.query_prefix {
                p = p.with_prefixes(EmbedPrefixes::query_only(prefix.clone()));
            }
            println!("model: {}", model_path.display());
            println!("pooling: {:?}", p.pooling());
            println!("query_prefix: {:?}", p.prefixes().query);
            BenchEmbedder::Encoder(Box::new(p))
        }
        ModelSource::StaticDir(dir) => {
            let mut p = StaticEmbeddingPipeline::<CpuRuntime>::from_dir(dir, device)?;
            if let Some(prefix) = &args.query_prefix {
                p = p.with_prefixes(EmbedPrefixes::query_only(prefix.clone()));
            }
            println!("static_dir: {}", dir.display());
            println!(
                "dim: {} vocab_size: {} dtype: {:?}",
                p.dim(),
                p.vocab_size(),
                p.dtype()
            );
            println!("normalize: {}", p.config().normalize);
            println!("query_prefix: {:?}", p.prefixes().query);
            BenchEmbedder::Static(Box::new(p))
        }
    };
    println!("candidates: {}", CANDIDATES.len());

    // Pre-encode and L2-normalize candidate cache.
    let candidate_vecs: Vec<Vec<f32>> = pipeline
        .embed_passages(&client, &CANDIDATES)?
        .into_iter()
        .map(|mut v| {
            l2_normalize_in_place(&mut v);
            v
        })
        .collect();

    // Warmup.
    let _ = pipeline.embed_query(&client, EVAL_CASES[0].query)?;

    // Measure goal encode + 40-candidate cosine scoring latency.
    let mut latencies_ms = Vec::with_capacity(args.iters);
    for i in 0..args.iters {
        let query = EVAL_CASES[i % EVAL_CASES.len()].query;
        let t0 = Instant::now();
        let mut q_vec = pipeline.embed_query(&client, query)?;
        l2_normalize_in_place(&mut q_vec);
        let mut best_score = f32::NEG_INFINITY;
        let mut best_idx = 0usize;
        for (idx, c_vec) in candidate_vecs.iter().enumerate() {
            let score = dot(&q_vec, c_vec);
            if score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        std::hint::black_box((best_idx, best_score));
        latencies_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    latencies_ms.sort_by(f64::total_cmp);

    println!(
        "latency ms (n={}): p50={:.2} p95={:.2} p99={:.2}",
        args.iters,
        percentile_ms(&latencies_ms, 0.50),
        percentile_ms(&latencies_ms, 0.95),
        percentile_ms(&latencies_ms, 0.99),
    );

    // Evaluate retrieval quality metrics.
    let mut pos_count = 0usize;
    let mut recall_at_1 = 0usize;
    let mut mrr_sum = 0.0f64;
    let mut neg_count = 0usize;
    let mut false_acts = 0usize;

    for case in &EVAL_CASES {
        let mut q_vec = pipeline.embed_query(&client, case.query)?;
        l2_normalize_in_place(&mut q_vec);
        let mut scored: Vec<(usize, f32)> = candidate_vecs
            .iter()
            .enumerate()
            .map(|(i, c)| (i, dot(&q_vec, c)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        let (top_idx, top_score) = scored[0];
        match case.expected {
            Some(target) => {
                pos_count += 1;
                if top_idx == target {
                    recall_at_1 += 1;
                }
                if let Some(pos) = scored.iter().position(|(i, _)| *i == target) {
                    mrr_sum += 1.0 / (pos as f64 + 1.0);
                }
                println!(
                    "  [{}] '{}' -> top={} ({:.3}) target={}",
                    case.kind, case.query, top_idx, top_score, target
                );
            }
            None => {
                neg_count += 1;
                if top_score >= args.threshold {
                    false_acts += 1;
                }
                println!(
                    "  [{}] '{}' -> top={} ({:.3}) act={}",
                    case.kind,
                    case.query,
                    top_idx,
                    top_score,
                    top_score >= args.threshold
                );
            }
        }
    }

    let r1 = if pos_count > 0 {
        recall_at_1 as f64 / pos_count as f64
    } else {
        0.0
    };
    let mrr = if pos_count > 0 {
        mrr_sum / pos_count as f64
    } else {
        0.0
    };
    let far = if neg_count > 0 {
        false_acts as f64 / neg_count as f64
    } else {
        0.0
    };

    println!(
        "metrics: recall@1={:.3} ({}/{}) mrr={:.3} false_act_rate={:.3} ({}/{} at threshold={:.2})",
        r1, recall_at_1, pos_count, mrr, far, false_acts, neg_count, args.threshold
    );

    Ok(())
}
