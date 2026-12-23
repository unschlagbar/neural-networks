//! Backend op seam for the `cpu` layers.

use crate::tensor::{FloatSlice, Tensor};

impl Tensor {
    /// SoftCap forward: `cap · tanh(self / cap)`, element-wise. Kernel: map.
    pub fn softcap(&self, cap: f32) -> Tensor {
        let mut y = Tensor::zeros(self.dims());
        for (o, &v) in y.data.iter_mut().zip(&self.data) {
            *o = cap * (v / cap).tanh();
        }
        y
    }

    /// SoftCap backward of the gradient `self`: `self · (1 − (y/cap)²)`, using the
    /// saved output `y`. Kernel: map over three aligned buffers.
    pub fn softcap_backward(&self, y: &Tensor, cap: f32) -> Tensor {
        let mut dx = Tensor::zeros(self.dims());
        for ((d, &g), &yv) in dx.data.iter_mut().zip(&self.data).zip(&y.data) {
            let t = yv / cap;
            *d = g * (1.0 - t * t);
        }
        dx
    }

    /// Copy `bias` (`[N]`) into every row of `self` (`[B, N]`). Used to seed a
    /// Linear's output before the `beta = 1` matmul accumulates on top. Kernel:
    /// row broadcast.
    pub fn broadcast_row(&mut self, bias: &Tensor) {
        let n = bias.len();
        for row in self.data.chunks_mut(n) {
            row.copy_from_slice(&bias.data);
        }
    }

    /// Add `bias` (`[N]`) to every row of `self` (`[B, N]`).
    pub fn add_row(&mut self, bias: &Tensor) {
        let n = bias.len();
        for row in self.data.chunks_mut(n) {
            for (v, &bv) in row.iter_mut().zip(&bias.data) {
                *v += bv;
            }
        }
    }

    /// Accumulate the column sum of `dy` (`[B, N]`) into `self` (`[N]`):
    /// `self[o] += Σ_batch dy[·, o]`. This is the bias gradient. Kernel: column
    /// reduction over the batch axis.
    pub fn add_col_sum(&mut self, dy: &Tensor) {
        let n = self.len();
        for row in dy.data.chunks(n) {
            for (o, v) in row.iter().enumerate() {
                self.data[o] += *v;
            }
        }
    }

    /// Gather rows of the table `self` (`[vocab, dim]`) by `ids` into a `[B, dim]` tensor.
    /// Kernel: indexed row copy.
    pub fn embedding_gather(&self, ids: &[usize], dim: usize) -> Tensor {
        let table = self;
        let mut out = Tensor::zeros(&[ids.len(), dim]);
        for (r, &id) in ids.iter().enumerate() {
            debug_assert!(id < table.rows(), "embedding id {id} out of range");
            out.data[r * dim..(r + 1) * dim].copy_from_slice(&table.data[id * dim..(id + 1) * dim]);
        }
        out
    }

    /// Scatter-add into the table gradient `self`: `self[ids[r]] += dy[r]`. Ids may
    /// repeat, so contributions sum. Kernel: indexed row scatter-add (atomicAdd on
    /// GPU when ids collide).
    pub fn embedding_scatter_add(&mut self, ids: &[usize], dy: &Tensor, dim: usize) {
        let dtable = self;
        for (r, &id) in ids.iter().enumerate() {
            let src = &dy.data[r * dim..(r + 1) * dim];
            let dst = &mut dtable.data[id * dim..(id + 1) * dim];
            for (a, b) in dst.iter_mut().zip(src) {
                *a += *b;
            }
        }
    }
}

/// Saved intermediates from an RMSNorm forward, consumed by its backward.
pub struct RmsForward {
    /// Normalized-and-scaled output `[B, F]`.
    pub out: Tensor,
    /// Normalized (pre-γ) activations `x̂` `[B, F]`, saved for backward.
    pub x_hat: Tensor,
    /// Per-(row, group) `1/rms`, length `B · (F/group)`.
    pub inv_rms: Vec<f32>,
}

/// Grouped RMSNorm with gain `gamma`: each row is normalized in contiguous
/// groups of `group` elements.
pub struct GroupRms<'a> {
    pub gamma: &'a Tensor,
    pub group: usize,
}

impl GroupRms<'_> {
    /// Forward. Each row of `x` (`[B, F]`) is split into `F / group`
    /// contiguous groups of size `group`; RMS is computed per group.
    pub fn forward(&self, x: &Tensor, eps: f32) -> RmsForward {
        let (gamma, group) = (self.gamma, self.group);
        let (b, f) = (x.rows(), x.cols());
        debug_assert_eq!(f % group, 0, "rms group {group} does not divide width {f}");
        debug_assert_eq!(gamma.len(), f, "rms gamma len != width");
        let groups_per_row = f / group;

        let mut out = Tensor::zeros(&[b, f]);
        let mut x_hat = Tensor::zeros(&[b, f]);
        let mut inv_rms = vec![0.0; b * groups_per_row];

        for r in 0..b {
            for g in 0..groups_per_row {
                let off = r * f + g * group;
                let g_off = g * group; // column offset for gamma
                let xin = &x.data[off..off + group];
                let ss = xin.sum_sq();
                let inv = 1.0 / (ss / group as f32 + eps).sqrt();
                inv_rms[r * groups_per_row + g] = inv;
                for i in 0..group {
                    let xh = xin[i] * inv;
                    x_hat.data[off + i] = xh;
                    out.data[off + i] = gamma.data[g_off + i] * xh;
                }
            }
        }
        RmsForward {
            out,
            x_hat,
            inv_rms,
        }
    }

    /// Backward. Accumulates the γ gradient into `dgamma` and
    /// returns `dX` `[B, F]`. Uses the `x_hat` / `inv_rms` saved by the forward.
    pub fn backward(
        &self,
        dy: &Tensor,
        x_hat: &Tensor,
        inv_rms: &[f32],
        dgamma: &mut Tensor,
    ) -> Tensor {
        let (gamma, group) = (self.gamma, self.group);
        let (b, f) = (dy.rows(), dy.cols());
        let groups_per_row = f / group;
        debug_assert_eq!(
            inv_rms.len(),
            b * groups_per_row,
            "rms inv_rms len mismatch"
        );

        let mut dx = Tensor::zeros(&[b, f]);
        for r in 0..b {
            for g in 0..groups_per_row {
                let off = r * f + g * group;
                let g_off = g * group;
                let inv = inv_rms[r * groups_per_row + g];
                let mut s = 0.0;
                for i in 0..group {
                    let dyxh = dy.data[off + i] * x_hat.data[off + i];
                    dgamma.data[g_off + i] += dyxh;
                    s += gamma.data[g_off + i] * dyxh;
                }
                let s_over_g = s / group as f32;
                for i in 0..group {
                    dx.data[off + i] = inv
                        * (gamma.data[g_off + i] * dy.data[off + i]
                            - x_hat.data[off + i] * s_over_g);
                }
            }
        }
        dx
    }
}
