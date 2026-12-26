use super::types::GgmlType;

/// Tensor info entry from a GGUF file
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub n_dims: u32,
    pub shape: Vec<usize>,
    pub ggml_type: GgmlType,
    pub offset: u64,
}

impl GgufTensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn size_bytes(&self) -> usize {
        let numel = self.numel();
        let bs = self.ggml_type.block_size();
        let bb = self.ggml_type.block_bytes();
        numel.div_ceil(bs) * bb
    }

    /// [`Self::size_bytes`], or `None` when neither it nor the size of the
    /// tensor decoded to `f32` fits in memory at all.
    pub(super) fn checked_size_bytes(&self) -> Option<usize> {
        let numel = self
            .shape
            .iter()
            .try_fold(1usize, |numel, &dim| numel.checked_mul(dim))?;
        numel.checked_mul(size_of::<f32>())?;
        numel
            .div_ceil(self.ggml_type.block_size())
            .checked_mul(self.ggml_type.block_bytes())
    }
}
