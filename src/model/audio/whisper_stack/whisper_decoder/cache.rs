//! KV cache types for the Whisper decoder.

use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// Default maximum target sequence length for Whisper decoders.
const DEFAULT_MAX_TARGET_POSITIONS: usize = 448;

/// KV cache for the full decoder, one entry per layer.
pub struct DecoderCache<R: Runtime> {
    pub layers: Vec<DecoderLayerCache<R>>,
}

impl<R: Runtime> DecoderCache<R> {
    /// Allocate an empty cache for `num_layers` layers with pre-allocation
    /// capacity `max_seq_len`.
    pub fn with_max_seq_len(num_layers: usize, max_seq_len: usize) -> Self {
        Self {
            layers: (0..num_layers)
                .map(|_| DecoderLayerCache::with_max_seq_len(max_seq_len))
                .collect(),
        }
    }

    /// Reset all layers for a new utterance.
    ///
    /// Resets `self_seq_len` to 0 while retaining pre-allocated self-attention
    /// KV buffers, and clears cached cross-attention K/V so stale encoder
    /// states never leak across utterances.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
    }

    /// Current populated self-attention sequence length.
    pub fn self_len(&self) -> usize {
        self.layers.first().map_or(0, DecoderLayerCache::self_len)
    }
}

/// Per-layer KV cache for the decoder.
///
/// - `self_k` / `self_v`: pre-allocated `[B, H, max_seq_len, D]` buffers
///   updated in-place via `KvCacheOps::kv_cache_update` as `self_seq_len`
///   advances.
/// - `cross_k` / `cross_v`: computed once from the encoder output at decode
///   start and reused on every step (`[B, H, S, D]`).
pub struct DecoderLayerCache<R: Runtime> {
    pub(super) self_k: Option<Tensor<R>>,
    pub(super) self_v: Option<Tensor<R>>,
    pub(super) self_seq_len: usize,
    pub(super) max_seq_len: usize,
    pub(super) cross_k: Option<Tensor<R>>,
    pub(super) cross_v: Option<Tensor<R>>,
}

impl<R: Runtime> DecoderLayerCache<R> {
    /// Create an empty per-layer cache with capacity `max_seq_len`.
    pub fn with_max_seq_len(max_seq_len: usize) -> Self {
        Self {
            self_k: None,
            self_v: None,
            self_seq_len: 0,
            max_seq_len,
            cross_k: None,
            cross_v: None,
        }
    }

    /// Reset this layer for a new utterance.
    ///
    /// Sets `self_seq_len` to 0 (keeping pre-allocated `self_k`/`self_v`
    /// buffers for reuse) and clears `cross_k`/`cross_v`.
    pub fn reset(&mut self) {
        self.self_seq_len = 0;
        self.cross_k = None;
        self.cross_v = None;
    }

    /// Current populated self-attention sequence length.
    pub fn self_len(&self) -> usize {
        self.self_seq_len
    }

    /// Pre-allocated self-attention sequence capacity.
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Backing self-attention K buffer `[B, H, max_seq_len, D]`, if allocated.
    pub fn self_k(&self) -> Option<&Tensor<R>> {
        self.self_k.as_ref()
    }

    /// Backing self-attention V buffer `[B, H, max_seq_len, D]`, if allocated.
    pub fn self_v(&self) -> Option<&Tensor<R>> {
        self.self_v.as_ref()
    }

    /// Cached cross-attention K tensor `[B, H, S, D]`, if populated.
    pub fn cross_k(&self) -> Option<&Tensor<R>> {
        self.cross_k.as_ref()
    }

    /// Cached cross-attention V tensor `[B, H, S, D]`, if populated.
    pub fn cross_v(&self) -> Option<&Tensor<R>> {
        self.cross_v.as_ref()
    }
}

impl<R: Runtime> Default for DecoderLayerCache<R> {
    fn default() -> Self {
        Self::with_max_seq_len(DEFAULT_MAX_TARGET_POSITIONS)
    }
}
