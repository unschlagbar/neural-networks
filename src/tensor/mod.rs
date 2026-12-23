//! Clean-room tensor system for the batched NN experiment (`cpu`).

pub mod activation;
pub mod gemm;

use rand::random_range;

/// Maximum tensor rank the system supports. The NN paths use `[B, F]` (rank 2)
/// and `[B, T, F]` (rank 3); the spare slot leaves room for a head axis
/// (e.g. `[B, T, heads, d]`) without growing the struct again.
pub const MAX_RANK: usize = 4;

/// A dense, row-major, contiguous tensor of `f32`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tensor {
    /// Dimension sizes; only `shape[..rank]` are valid, trailing slots are 0.
    pub shape: [usize; MAX_RANK],
    pub rank: usize,
    pub data: Vec<f32>,
}

/// Reductions over `f32` slices. Algebraic ops let LLVM reassociate the sum
/// into vector lanes and fuse each product into an FMA; plain `+` keeps a
/// serial dependency chain.
pub trait FloatSlice {
    /// `Σ a·b`.
    fn dot(&self, b: &[f32]) -> f32;
    /// `Σ x²`.
    fn sum_sq(&self) -> f32;
    /// `Σ x`.
    fn sum(&self) -> f32;
    /// Root mean square; 0 for an empty slice.
    fn rms(&self) -> f32;
}

impl FloatSlice for [f32] {
    #[inline]
    fn dot(&self, b: &[f32]) -> f32 {
        debug_assert_eq!(self.len(), b.len());
        self.iter()
            .zip(b)
            .fold(0.0, |s, (&x, &y)| s.algebraic_add(x.algebraic_mul(y)))
    }

    #[inline]
    fn sum_sq(&self) -> f32 {
        self.iter()
            .fold(0.0, |s, &v| s.algebraic_add(v.algebraic_mul(v)))
    }

    #[inline]
    fn sum(&self) -> f32 {
        self.iter().fold(0.0, |s, &v| s.algebraic_add(v))
    }

    fn rms(&self) -> f32 {
        if self.is_empty() {
            return 0.0;
        }
        (self.iter().map(|s| s * s).sum::<f32>() / self.len() as f32).sqrt()
    }
}

impl Tensor {
    /// Copy `dims` into a zero-filled `[usize; MAX_RANK]`, checking the rank bound.
    #[inline]
    fn shape_array(dims: &[usize]) -> [usize; MAX_RANK] {
        assert!(
            dims.len() <= MAX_RANK,
            "rank {} exceeds MAX_RANK {MAX_RANK}",
            dims.len()
        );
        let mut s = [0usize; MAX_RANK];
        s[..dims.len()].copy_from_slice(dims);
        s
    }

    /// Lay `[rows, ·]` weight (or `[·]` bias) tensors side by side into the one matrix
    /// a fused projection holds.
    pub fn concat_cols(parts: &[&Tensor]) -> Tensor {
        let rows = if parts[0].dims().len() == 1 {
            1
        } else {
            parts[0].dims()[0]
        };
        let cols: Vec<usize> = parts.iter().map(|p| p.data.len() / rows).collect();
        let total: usize = cols.iter().sum();
        let mut data = Vec::with_capacity(rows * total);
        for r in 0..rows {
            for (p, c) in parts.iter().zip(&cols) {
                data.extend_from_slice(&p.data[r * c..(r + 1) * c]);
            }
        }
        let dims: &[usize] = if parts[0].dims().len() == 1 {
            &[total]
        } else {
            &[rows, total]
        };
        Tensor::new(dims, data)
    }

    /// Build from an explicit shape and backing data. Panics if they disagree.
    pub fn new(dims: &[usize], data: Vec<f32>) -> Self {
        let n: usize = dims.iter().product();
        assert_eq!(
            n,
            data.len(),
            "Tensor::new — shape {dims:?} implies {n} elements but data has {}",
            data.len()
        );
        Self {
            shape: Self::shape_array(dims),
            rank: dims.len(),
            data,
        }
    }

    /// All-zeros tensor of the given shape.
    pub fn zeros(dims: &[usize]) -> Self {
        let n: usize = dims.iter().product();
        Self {
            shape: Self::shape_array(dims),
            rank: dims.len(),
            data: vec![0.0; n],
        }
    }

    /// Uniform `[-scale, scale)` init — used for weight matrices.
    pub fn random(dims: &[usize], scale: f32) -> Self {
        let n: usize = dims.iter().product();
        let data = (0..n).map(|_| random_range(-scale..scale)).collect();
        Self {
            shape: Self::shape_array(dims),
            rank: dims.len(),
            data,
        }
    }

    /// Uniform `[-scale, scale)` from a fixed `seed` — the reproducible twin of
    /// [`Self::random`].
    pub fn random_seeded(dims: &[usize], scale: f32, seed: u64) -> Self {
        let n: usize = dims.iter().product();
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let data = (0..n)
            .map(|_| {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                // Top 24 bits -> [0, 1), then to [-scale, scale).
                let u = (z >> 40) as f32 / (1u32 << 24) as f32;
                (u * 2.0 - 1.0) * scale
            })
            .collect();
        Self {
            shape: Self::shape_array(dims),
            rank: dims.len(),
            data,
        }
    }

    /// Xavier/Glorot-uniform init for a `[fan_in, fan_out]` weight matrix.
    pub fn xavier(fan_in: usize, fan_out: usize) -> Self {
        let scale = (6.0 / (fan_in as f32 + fan_out as f32)).sqrt();
        Self::random(&[fan_in, fan_out], scale)
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// The valid dimension sizes as a slice (`shape[..rank]`).
    #[inline]
    pub fn dims(&self) -> &[usize] {
        &self.shape[..self.rank]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Rows of a 2D tensor (panics if not rank 2).
    #[inline]
    pub fn rows(&self) -> usize {
        assert_eq!(self.rank(), 2, "rows(): tensor is rank {}", self.rank());
        self.shape[0]
    }

    /// Columns of a 2D tensor (panics if not rank 2).
    #[inline]
    pub fn cols(&self) -> usize {
        assert_eq!(self.rank(), 2, "cols(): tensor is rank {}", self.rank());
        self.shape[1]
    }

    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Reinterpret the buffer under a new shape (same element count). Cheap:
    /// no data is moved, since everything is row-major contiguous.
    pub fn reshape(&self, dims: &[usize]) -> Self {
        let n: usize = dims.iter().product();
        assert_eq!(
            n,
            self.data.len(),
            "reshape {:?} -> {dims:?} changes element count",
            self.dims()
        );
        Self {
            shape: Self::shape_array(dims),
            rank: dims.len(),
            data: self.data.clone(),
        }
    }

    /// Row `r` of a 2D tensor as a slice.
    #[inline]
    pub fn row(&self, r: usize) -> &[f32] {
        let c = self.cols();
        &self.data[r * c..(r + 1) * c]
    }

    /// Set every element to zero (reused across steps to avoid reallocation).
    pub fn zero_(&mut self) {
        self.data.iter_mut().for_each(|x| *x = 0.0);
    }

    /// Reuse this tensor's buffer under `dims` when the element count is
    /// unchanged (just relabels the shape — no allocation, contents left as-is
    /// for the caller to overwrite); otherwise reallocate as zeros. Used to pool
    /// scratch/state buffers across forward calls so steady-state training does
    /// no per-step allocation.
    pub fn fit(&mut self, dims: &[usize]) {
        let n: usize = dims.iter().product();
        if self.data.len() == n {
            self.shape = Self::shape_array(dims);
            self.rank = dims.len();
        } else {
            *self = Tensor::zeros(dims);
        }
    }
}
