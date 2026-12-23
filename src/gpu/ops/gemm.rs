//! GEMMs: fp32 cuBLAS in the three transpose forms, bf16 `cublasGemmEx`, and strided-batched products.

use cudarc::cublas::sys::cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T};

use cudarc::cublas::{Gemm, GemmConfig, StridedBatchedConfig};

use cudarc::driver::PushKernelArg;

use crate::gpu::{GTensor, Gpu};

/// GEMMs on one device: fp32 cuBLAS, bf16 `cublasGemmEx` and cuBLASLt, strided-batched.
#[derive(Clone, Copy)]
pub struct Matmul<'g> {
    pub(crate) gpu: &'g Gpu,
}

impl Gpu {
    pub fn matmul(&self) -> Matmul<'_> {
        Matmul { gpu: self }
    }
}

/// Which transpose form a [`Matmul::bf16_into`] call wants; the same three shapes
/// the fp32 wrappers above expose.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MmForm {
    /// `C = A · B` — forward.
    Nn,
    /// `C = A · Bᵀ` — input gradient (`dX = dY · Wᵀ`).
    Nt,
    /// `C = Aᵀ · B` — weight gradient (`dW += Xᵀ · dY`).
    Tn,
}

impl Matmul<'_> {
    /// `C = A · B + beta·C` for row-major `A(M×K)`, `B(K×N)`, writing into an
    /// existing `C(M×N)`. `beta = 0` overwrites, `beta = 1` accumulates (bias-seeded
    /// forward). Uses cuBLAS via the operand-swap trick: cuBLAS computes column-major
    /// `Cᵀ(N×M) = Bᵀ·Aᵀ`, which is exactly our row-major `C` in memory.
    pub fn nn_into(&self, a: &GTensor<f32>, b: &GTensor<f32>, c: &mut GTensor<f32>, beta: f32) {
        let (m, ka) = (a.rows(), a.cols());
        let (kb, n) = (b.rows(), b.cols());
        assert_eq!(ka, kb, "matmul: inner dims {ka} != {kb}");
        assert_eq!((c.rows(), c.cols()), (m, n), "matmul: C shape mismatch");
        let cfg = GemmConfig {
            transa: CUBLAS_OP_N,
            transb: CUBLAS_OP_N,
            m: n as i32,
            n: m as i32,
            k: ka as i32,
            alpha: 1.0,
            lda: n as i32,
            ldb: ka as i32,
            beta,
            ldc: n as i32,
        };
        unsafe { self.gpu.blas.gemm(cfg, &b.buf, &a.buf, &mut c.buf) }.expect("cublas gemm nn");
    }

    /// `C = A · Bᵀ + beta·C` for row-major `A(M×K)`, `B(N×K)` → `C(M×N)`. The
    /// input-gradient form (`dX = dY · Wᵀ`).
    pub fn nt_into(&self, a: &GTensor<f32>, b: &GTensor<f32>, c: &mut GTensor<f32>, beta: f32) {
        let (m, ka) = (a.rows(), a.cols());
        let (n, kb) = (b.rows(), b.cols());
        assert_eq!(ka, kb, "matmul_nt: inner dims {ka} != {kb}");
        assert_eq!((c.rows(), c.cols()), (m, n), "matmul_nt: C shape mismatch");
        let cfg = GemmConfig {
            transa: CUBLAS_OP_T,
            transb: CUBLAS_OP_N,
            m: n as i32,
            n: m as i32,
            k: ka as i32,
            alpha: 1.0,
            lda: ka as i32,
            ldb: ka as i32,
            beta,
            ldc: n as i32,
        };
        unsafe { self.gpu.blas.gemm(cfg, &b.buf, &a.buf, &mut c.buf) }.expect("cublas gemm nt");
    }

    /// `C = Aᵀ · B + beta·C` for row-major `A(K×M)`, `B(K×N)` → `C(M×N)`. The
    /// weight-gradient form (`dW += Xᵀ · dY`, used with `beta = 1`).
    pub fn tn_into(&self, a: &GTensor<f32>, b: &GTensor<f32>, c: &mut GTensor<f32>, beta: f32) {
        let (ka, m) = (a.rows(), a.cols());
        let (kb, n) = (b.rows(), b.cols());
        assert_eq!(ka, kb, "matmul_tn: outer dims {ka} != {kb}");
        assert_eq!((c.rows(), c.cols()), (m, n), "matmul_tn: C shape mismatch");
        let cfg = GemmConfig {
            transa: CUBLAS_OP_N,
            transb: CUBLAS_OP_T,
            m: n as i32,
            n: m as i32,
            k: ka as i32,
            alpha: 1.0,
            lda: n as i32,
            ldb: m as i32,
            beta,
            ldc: n as i32,
        };
        unsafe { self.gpu.blas.gemm(cfg, &b.buf, &a.buf, &mut c.buf) }.expect("cublas gemm tn");
    }

    /// Whether GEMMs run with bf16 operands. Follows the same switch as slab storage
    /// (`GPU_NO_BF16=1` disables) and additionally needs the cast kernels.
    pub fn bf16_enabled(&self) -> bool {
        self.gpu.bf16_storage()
    }

    /// `C = op(A) · op(B) + beta·C` with **bf16 operands and an fp32 accumulator**,
    /// via `cublasGemmEx`.
    pub fn bf16_into(
        &self,
        form: MmForm,
        a: &crate::gpu::GTensor<u16>,
        b: &crate::gpu::GTensor<u16>,
        c: &mut GTensor<f32>,
        beta: f32,
    ) {
        use cudarc::driver::DevicePtrMut;
        let dims = (c.rows(), c.cols());
        let (pc, _rc) = c.buf.device_ptr_mut(&self.gpu.stream);
        self.bf16_raw(form, a, b, pc, dims, false, beta);
    }

    /// [`Self::bf16_into`] with a bf16 `C`, rounded once from the fp32 accumulator.
    pub fn bf16_into_narrow(
        &self,
        form: MmForm,
        a: &crate::gpu::GTensor<u16>,
        b: &crate::gpu::GTensor<u16>,
        c: &mut crate::gpu::GTensor<u16>,
    ) {
        use cudarc::driver::DevicePtrMut;
        let dims = (c.dims()[0], c.dims()[1]);
        let (pc, _rc) = c.buf.device_ptr_mut(&self.gpu.stream);
        self.bf16_raw(form, a, b, pc, dims, true, 0.0);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bf16_raw(
        &self,
        form: MmForm,
        a: &crate::gpu::GTensor<u16>,
        b: &crate::gpu::GTensor<u16>,
        pc: u64,
        c_dims: (usize, usize),
        c_bf16: bool,
        beta: f32,
    ) {
        use cudarc::cublas::sys;
        use cudarc::driver::DevicePtr;

        let (m, ka, n, kb) = match form {
            MmForm::Nn => (a.dims()[0], a.dims()[1], b.dims()[1], b.dims()[0]),
            MmForm::Nt => (a.dims()[0], a.dims()[1], b.dims()[0], b.dims()[1]),
            MmForm::Tn => (a.dims()[1], a.dims()[0], b.dims()[1], b.dims()[0]),
        };
        assert_eq!(ka, kb, "matmul_bf16: inner dims {ka} != {kb}");
        assert_eq!(c_dims, (m, n), "matmul_bf16: C shape mismatch");

        // Mirrors the fp32 wrappers' (transa, transb, lda, ldb) per form.
        let (transa, transb, lda, ldb) = match form {
            MmForm::Nn => (CUBLAS_OP_N, CUBLAS_OP_N, n, ka),
            MmForm::Nt => (CUBLAS_OP_T, CUBLAS_OP_N, ka, ka),
            MmForm::Tn => (CUBLAS_OP_N, CUBLAS_OP_T, n, m),
        };
        let (alpha, beta) = (1.0f32, beta);
        let (pa, _ra) = a.buf.device_ptr(&self.gpu.stream);
        let (pb, _rb) = b.buf.device_ptr(&self.gpu.stream);
        let ctype = if c_bf16 {
            sys::cudaDataType_t::CUDA_R_16BF
        } else {
            sys::cudaDataType_t::CUDA_R_32F
        };

        // SAFETY: the handle is live, the three pointers are device allocations of at
        // least the sizes the shape asserts above imply, and the leading dimensions are
        // the same ones the parity-tested fp32 wrappers use for this form.
        unsafe {
            cudarc::cublas::result::gemm_ex(
                *self.gpu.blas.handle(),
                transa,
                transb,
                n as i32, // swapped m/n: we are computing Cᵀ
                m as i32,
                ka as i32,
                (&alpha) as *const f32 as *const _,
                pb as *const _, // operand swap: B first
                sys::cudaDataType_t::CUDA_R_16BF,
                lda as i32,
                pa as *const _,
                sys::cudaDataType_t::CUDA_R_16BF,
                ldb as i32,
                (&beta) as *const f32 as *const _,
                pc as *mut _,
                ctype,
                n as i32,
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        }
        .expect("cublas gemm_ex bf16");
    }

    /// `C = A·B + bias`, bf16 out, bias fused into the GEMM epilogue.
    pub fn bf16_bias_into(
        &self,
        a: &crate::gpu::GTensor<u16>,
        b: &crate::gpu::GTensor<u16>,
        bias: &crate::gpu::GTensor<u16>,
        c: &mut crate::gpu::GTensor<u16>,
    ) {
        use cudarc::cublaslt::{CudaBlasLT, Matmul, MatmulConfig};

        let (m, ka) = (a.dims()[0], a.dims()[1]);
        let (kb, n) = (b.dims()[0], b.dims()[1]);
        assert_eq!(ka, kb, "matmul_bf16_bias: inner dims {ka} != {kb}");
        assert_eq!(c.dims(), [m, n], "matmul_bf16_bias: C shape");
        assert_eq!(bias.len(), n, "matmul_bf16_bias: bias width");

        let cfg = MatmulConfig {
            transa: false,
            transb: false,
            m: n as u64,
            n: m as u64,
            k: ka as u64,
            alpha: 1.0,
            lda: n as i64,
            ldb: ka as i64,
            beta: 0.0,
            ldc: n as i64,
            stride_a: None,
            stride_b: None,
            stride_c: None,
            stride_bias: None,
            batch_size: None,
            transc: false,
        };

        // `GTensor<u16>` holds bf16 as `u16`; `Matmul<bf16>` wants `DevicePtr<bf16>`.
        //
        // SAFETY: both are plain 16-bit types with identical layout, and the slices are
        // device allocations of the sizes the shape asserts above imply.
        let (a_bf, b_bf, bias_bf) = unsafe {
            (
                a.buf
                    .transmute::<half::bf16>(a.buf.len())
                    .expect("bf16 view of a"),
                b.buf
                    .transmute::<half::bf16>(b.buf.len())
                    .expect("bf16 view of b"),
                bias.buf
                    .transmute::<half::bf16>(bias.buf.len())
                    .expect("bf16 view of bias"),
            )
        };
        let c_len = c.buf.len();
        let mut c_bf = unsafe {
            c.buf
                .transmute_mut::<half::bf16>(c_len)
                .expect("bf16 view of c")
        };

        // SAFETY: shapes and leading dimensions are asserted above; the buffers are live
        // allocations on `gpu.stream`, the stream the Lt handle was built on.
        unsafe {
            <CudaBlasLT as Matmul<half::bf16>>::matmul(
                &self.gpu.blas_lt,
                cfg,
                &b_bf,
                &a_bf,
                &mut c_bf,
                Some(&bias_bf),
                None,
            )
        }
        .expect("cublasLt matmul bf16 + bias");
    }

    /// Round `t` to bf16 precision in place, leaving it fp32.
    pub fn quantize_bf16_(&self, t: &mut GTensor<f32>) {
        let n = t.len();
        if n == 0 {
            return;
        }
        let f = self.gpu.kernels.get("quantize_bf16_inplace");
        let n_i = n as i32;
        let mut b = self.gpu.stream.launch_builder(&f);
        b.arg(&mut t.buf).arg(&n_i);
        unsafe { b.launch(self.gpu.elem_cfg(n as u32)) }.expect("quantize_bf16_inplace");
    }

    /// `C = A · B` (fresh allocation). Convenience wrapper over [`Self::nn_into`].
    pub fn nn(&self, a: &GTensor<f32>, b: &GTensor<f32>) -> GTensor<f32> {
        let mut c = GTensor::uninit(self.gpu, &[a.rows(), b.cols()]);
        self.nn_into(a, b, &mut c, 0.0);
        c
    }

    /// `C = A · Bᵀ` (fresh allocation). Convenience wrapper over [`Self::nt_into`].
    pub fn nt(&self, a: &GTensor<f32>, b: &GTensor<f32>) -> GTensor<f32> {
        let mut c = GTensor::uninit(self.gpu, &[a.rows(), b.rows()]);
        self.nt_into(a, b, &mut c, 0.0);
        c
    }

    /// `C = Aᵀ · B` (fresh allocation). Convenience wrapper over [`Self::tn_into`].
    pub fn tn(&self, a: &GTensor<f32>, b: &GTensor<f32>) -> GTensor<f32> {
        let mut c = GTensor::uninit(self.gpu, &[a.cols(), b.cols()]);
        self.tn_into(a, b, &mut c, 0.0);
        c
    }

    /// Strided-batched `Cᵀ = op(B)·op(A)`, operands rounded to TF32 on the tensor cores.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn batched(
        &self,
        cfg: StridedBatchedConfig<f32>,
        b: &GTensor<f32>,
        a: &GTensor<f32>,
        c: &mut GTensor<f32>,
        what: &str,
    ) {
        use cudarc::cublas::sys;
        use cudarc::driver::{DevicePtr, DevicePtrMut};

        let g = cfg.gemm;
        let (pb, _rb) = b.buf.device_ptr(&self.gpu.stream);
        let (pa, _ra) = a.buf.device_ptr(&self.gpu.stream);
        let (pc, _rc) = c.buf.device_ptr_mut(&self.gpu.stream);

        // SAFETY: same operands, leading dimensions and strides the typed wrapper would
        // pass; only the compute type differs.
        unsafe {
            cudarc::cublas::result::gemm_strided_batched_ex(
                *self.gpu.blas.handle(),
                g.transa,
                g.transb,
                g.m,
                g.n,
                g.k,
                (&g.alpha) as *const f32 as *const _,
                pb as *const _,
                sys::cudaDataType_t::CUDA_R_32F,
                g.lda,
                cfg.stride_a,
                pa as *const _,
                sys::cudaDataType_t::CUDA_R_32F,
                g.ldb,
                cfg.stride_b,
                (&g.beta) as *const f32 as *const _,
                pc as *mut _,
                sys::cudaDataType_t::CUDA_R_32F,
                g.ldc,
                cfg.stride_c,
                cfg.batch_size,
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        }
        .unwrap_or_else(|e| panic!("cublas gemm_strided_batched_ex {what}: {e:?}"));
    }

    /// `C[g] = A[g] · B[g]` for `A[batch,M,K]`, `B[batch,K,N]` → `C[batch,M,N]`.
    pub fn batched_nn(&self, a: &GTensor<f32>, b: &GTensor<f32>) -> GTensor<f32> {
        let (batch, m, ka) = (a.shape[0], a.shape[1], a.shape[2]);
        let (kb, n) = (b.shape[1], b.shape[2]);
        assert_eq!(ka, kb, "matmul_batched_nn: inner dims {ka} != {kb}");
        assert_eq!(batch, b.shape[0], "matmul_batched_nn: batch mismatch");
        let mut c = GTensor::uninit(self.gpu, &[batch, m, n]);
        let gemm = GemmConfig {
            transa: CUBLAS_OP_N,
            transb: CUBLAS_OP_N,
            m: n as i32,
            n: m as i32,
            k: ka as i32,
            alpha: 1.0,
            lda: n as i32,
            ldb: ka as i32,
            beta: 0.0,
            ldc: n as i32,
        };
        let cfg = StridedBatchedConfig {
            gemm,
            batch_size: batch as i32,
            stride_a: (kb * n) as i64,
            stride_b: (m * ka) as i64,
            stride_c: (m * n) as i64,
        };
        self.batched(cfg, b, a, &mut c, "nn");
        c
    }

    /// `C[g] = A[g] · B[g]ᵀ` for `A[batch,M,K]`, `B[batch,N,K]` → `C[batch,M,N]`.
    pub fn batched_nt(&self, a: &GTensor<f32>, b: &GTensor<f32>) -> GTensor<f32> {
        let (batch, m, ka) = (a.shape[0], a.shape[1], a.shape[2]);
        let (n, kb) = (b.shape[1], b.shape[2]);
        assert_eq!(ka, kb, "matmul_batched_nt: inner dims {ka} != {kb}");
        assert_eq!(batch, b.shape[0], "matmul_batched_nt: batch mismatch");
        let mut c = GTensor::uninit(self.gpu, &[batch, m, n]);
        let gemm = GemmConfig {
            transa: CUBLAS_OP_T,
            transb: CUBLAS_OP_N,
            m: n as i32,
            n: m as i32,
            k: ka as i32,
            alpha: 1.0,
            lda: ka as i32,
            ldb: ka as i32,
            beta: 0.0,
            ldc: n as i32,
        };
        let cfg = StridedBatchedConfig {
            gemm,
            batch_size: batch as i32,
            stride_a: (n * kb) as i64,
            stride_b: (m * ka) as i64,
            stride_c: (m * n) as i64,
        };
        self.batched(cfg, b, a, &mut c, "nt");
        c
    }

    /// `C[g] = A[g]ᵀ · B[g]` for `A[batch,K,M]`, `B[batch,K,N]` → `C[batch,M,N]`.
    pub fn batched_tn(&self, a: &GTensor<f32>, b: &GTensor<f32>) -> GTensor<f32> {
        let (batch, ka, m) = (a.shape[0], a.shape[1], a.shape[2]);
        let (kb, n) = (b.shape[1], b.shape[2]);
        assert_eq!(ka, kb, "matmul_batched_tn: outer dims {ka} != {kb}");
        assert_eq!(batch, b.shape[0], "matmul_batched_tn: batch mismatch");
        let mut c = GTensor::uninit(self.gpu, &[batch, m, n]);
        let gemm = GemmConfig {
            transa: CUBLAS_OP_N,
            transb: CUBLAS_OP_T,
            m: n as i32,
            n: m as i32,
            k: ka as i32,
            alpha: 1.0,
            lda: n as i32,
            ldb: m as i32,
            beta: 0.0,
            ldc: n as i32,
        };
        let cfg = StridedBatchedConfig {
            gemm,
            batch_size: batch as i32,
            stride_a: (kb * n) as i64,
            stride_b: (ka * m) as i64,
            stride_c: (m * n) as i64,
        };
        self.batched(cfg, b, a, &mut c, "tn");
        c
    }
}
