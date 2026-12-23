//! bf16 GEMMs through cuBLASLt with a fused epilogue (bias, or the bias gradient), and the per-shape plan cache.

use std::cell::RefCell;

use std::collections::HashMap;

use crate::gpu::ops::*;

use crate::gpu::GTensor;

/// What a [`Matmul::bf16_lt`] does after the product.
pub enum LtEpilogue<'a> {
    None,
    /// `D += bias`, one entry per output column.
    Bias(&'a GTensor<f32>),
    /// [`MmForm::Tn`] only: also WRITE the column sums of the right operand (`dY`)
    /// into `db` — the bias gradient, reduced inside the `dW` GEMM.
    BgradA(&'a mut GTensor<f32>),
}

/// One cached cuBLASLt plan: descriptors and the heuristic's algorithm for a shape.
/// Pointers (operands, bias) are bound per call, so a plan is reused across buffers.
pub(crate) struct LtPlan {
    desc: cudarc::cublaslt::sys::cublasLtMatmulDesc_t,
    la: cudarc::cublaslt::sys::cublasLtMatrixLayout_t,
    lb: cudarc::cublaslt::sys::cublasLtMatrixLayout_t,
    lc: cudarc::cublaslt::sys::cublasLtMatrixLayout_t,
    algo: cudarc::cublaslt::sys::cublasLtMatmulAlgo_t,
}

impl LtPlan {
    /// The plan for one shape, or `None` when the heuristic finds nothing.
    fn build(
        handle: cudarc::cublaslt::sys::cublasLtHandle_t,
        form: MmForm,
        m: usize,
        n: usize,
        k: usize,
        tag: u8,
    ) -> Option<LtPlan> {
        use cudarc::cublaslt::result;
        use cudarc::cublaslt::sys::{
            cublasComputeType_t, cublasLtEpilogue_t as Epi, cublasLtMatmulDescAttributes_t as Attr,
            cudaDataType_t as Dt,
        };

        // Column-major view of the swapped product: D'(n×m) = op(B')·op(A').
        // Transposes are cublasOperation_t values: 0 = N, 1 = T.
        let (ta, tb, lda, ldb): (i32, i32, usize, usize) = match form {
            MmForm::Nn => (0, 0, n, k),
            MmForm::Nt => (1, 0, k, k),
            MmForm::Tn => (0, 1, n, m),
        };
        let (a_rows, a_cols) = if ta == 0 { (n, k) } else { (k, n) };
        let (b_rows, b_cols) = if tb == 0 { (k, m) } else { (m, k) };
        let epilogue = match tag {
            0 => Epi::CUBLASLT_EPILOGUE_DEFAULT,
            1 => Epi::CUBLASLT_EPILOGUE_BIAS,
            _ => Epi::CUBLASLT_EPILOGUE_BGRADA,
        };

        // SAFETY: plain descriptor construction; every handle is either moved into the
        // returned plan (destroyed by its Drop) or destroyed on the failure path.
        unsafe {
            let desc =
                result::create_matmul_desc(cublasComputeType_t::CUBLAS_COMPUTE_32F, Dt::CUDA_R_32F)
                    .ok()?;
            let set = |attr, v: *const std::ffi::c_void, size| {
                result::set_matmul_desc_attribute(desc, attr, v, size).is_ok()
            };
            let ok = set(
                Attr::CUBLASLT_MATMUL_DESC_TRANSA,
                (&ta) as *const _ as *const _,
                std::mem::size_of::<i32>(),
            ) && set(
                Attr::CUBLASLT_MATMUL_DESC_TRANSB,
                (&tb) as *const _ as *const _,
                std::mem::size_of::<i32>(),
            ) && set(
                Attr::CUBLASLT_MATMUL_DESC_EPILOGUE,
                (&epilogue) as *const _ as *const _,
                std::mem::size_of::<Epi>(),
            );
            let la = result::create_matrix_layout(
                Dt::CUDA_R_16BF,
                a_rows as u64,
                a_cols as u64,
                lda as i64,
            )
            .ok();
            let lb = result::create_matrix_layout(
                Dt::CUDA_R_16BF,
                b_rows as u64,
                b_cols as u64,
                ldb as i64,
            )
            .ok();
            let lc =
                result::create_matrix_layout(Dt::CUDA_R_32F, n as u64, m as u64, n as i64).ok();
            let (Some(la), Some(lb), Some(lc), true) = (la, lb, lc, ok) else {
                for l in [la, lb, lc].into_iter().flatten() {
                    let _ = result::destroy_matrix_layout(l);
                }
                let _ = result::destroy_matmul_desc(desc);
                return None;
            };
            let mut plan = LtPlan {
                desc,
                la,
                lb,
                lc,
                algo: std::mem::zeroed(),
            };
            let pref = result::create_matmul_pref().ok()?;
            let heur = result::get_matmul_algo_heuristic(handle, desc, la, lb, lc, lc, pref);
            let _ = result::destroy_matmul_pref(pref);
            let heur = heur.ok()?;
            plan.algo = heur.algo;
            Some(plan)
        }
    }
}

impl Drop for LtPlan {
    fn drop(&mut self) {
        use cudarc::cublaslt::result;
        // SAFETY: each handle was created by `LtPlan::build` and is destroyed only here.
        unsafe {
            let _ = result::destroy_matrix_layout(self.la);
            let _ = result::destroy_matrix_layout(self.lb);
            let _ = result::destroy_matrix_layout(self.lc);
            let _ = result::destroy_matmul_desc(self.desc);
        }
    }
}

/// Plans kept per thread before the cache starts over.
pub(crate) const LT_PLANS_MAX: usize = 4096;

thread_local! {
    /// `(handle, form, m, n, k, epilogue tag, beta == 0)` → plan; `None` remembers a
    /// shape the heuristic has no algorithm for.
    static LT_PLANS: RefCell<HashMap<(usize, u8, usize, usize, usize, u8, bool), Option<LtPlan>>> =
        RefCell::new(HashMap::new());
}

impl Matmul<'_> {
    /// `D = op(A)·op(B) + beta·C` with bf16 operands, fp32 `C`/`D` and an epilogue, via
    /// cuBLASLt. Same forms and operand swap as [`Self::bf16_into`]. `c` is the addend
    /// when it is not `D` itself (a residual); `None` means `D` is read when `beta != 0`.
    /// Returns `false`, having done nothing, when cuBLASLt has no algorithm for the shape
    /// or an operand is not 16-byte aligned; the caller then takes its unfused path.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_lt(
        &self,
        form: MmForm,
        a: &crate::gpu::GTensor<u16>,
        b: &crate::gpu::GTensor<u16>,
        c: Option<&GTensor<f32>>,
        d: &mut GTensor<f32>,
        beta: f32,
        epi: LtEpilogue<'_>,
    ) -> bool {
        use cudarc::cublaslt::sys::cublasLtMatmulDescAttributes_t as Attr;
        use cudarc::cublaslt::{result, safe::MatmulShared};
        use cudarc::driver::{DevicePtr, DevicePtrMut};

        let (m, ka, n, kb) = match form {
            MmForm::Nn => (a.dims()[0], a.dims()[1], b.dims()[1], b.dims()[0]),
            MmForm::Nt => (a.dims()[0], a.dims()[1], b.dims()[0], b.dims()[1]),
            MmForm::Tn => (a.dims()[1], a.dims()[0], b.dims()[1], b.dims()[0]),
        };
        assert_eq!(ka, kb, "matmul_bf16_lt: inner dims {ka} != {kb}");
        assert_eq!((d.rows(), d.cols()), (m, n), "matmul_bf16_lt: D shape");
        if let Some(c) = c {
            assert_eq!((c.rows(), c.cols()), (m, n), "matmul_bf16_lt: C shape");
        }
        let tag = match &epi {
            LtEpilogue::None => 0u8,
            LtEpilogue::Bias(bias) => {
                assert_eq!(bias.len(), n, "matmul_bf16_lt: bias width");
                1
            }
            LtEpilogue::BgradA(db) => {
                assert!(
                    form == MmForm::Tn,
                    "matmul_bf16_lt: BgradA needs the Tn form"
                );
                assert_eq!(db.len(), n, "matmul_bf16_lt: bias-gradient width");
                2
            }
        };

        let stream = &self.gpu.stream;
        let (pa, _ra) = a.buf.device_ptr(stream);
        let (pb, _rb) = b.buf.device_ptr(stream);
        let (pd, _rd) = d.buf.device_ptr_mut(stream);
        let (pc, _rc) = match c {
            Some(c) => {
                let (p, r) = c.buf.device_ptr(stream);
                (p, Some(r))
            }
            None => (pd, None),
        };
        let (pbias, _rbias) = match &epi {
            LtEpilogue::None => (0, None),
            LtEpilogue::Bias(t) => {
                let (p, r) = t.buf.device_ptr(stream);
                (p, Some(r))
            }
            LtEpilogue::BgradA(t) => {
                let (p, r) = t.buf.device_ptr(stream);
                (p, Some(r))
            }
        };
        if [pa, pb, pc, pd].iter().any(|p| p % 16 != 0) || (tag != 0 && pbias % 16 != 0) {
            return false;
        }

        let handle = *self.gpu.blas_lt.handle();
        let form_tag = match form {
            MmForm::Nn => 0u8,
            MmForm::Nt => 1,
            MmForm::Tn => 2,
        };
        let key = (handle as usize, form_tag, m, n, ka, tag, beta == 0.0);

        LT_PLANS.with(|plans| {
            let mut plans = plans.borrow_mut();
            // Encoder and decoder groups bring a new row count most windows.
            if plans.len() >= LT_PLANS_MAX && !plans.contains_key(&key) {
                plans.clear();
            }
            let plan = plans
                .entry(key)
                .or_insert_with(|| LtPlan::build(handle, form, m, n, ka, tag));
            let Some(plan) = plan.as_ref() else {
                return false;
            };
            // SAFETY: the plan's descriptors are live; the pointers are device
            // allocations of the sizes asserted above, recorded on `stream`, the stream
            // the Lt handle was built on. Plans are built without a workspace.
            unsafe {
                if tag != 0 {
                    result::set_matmul_desc_attribute(
                        plan.desc,
                        Attr::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                        (&pbias) as *const u64 as *const _,
                        std::mem::size_of::<u64>(),
                    )
                    .expect("Lt bias pointer");
                }
                let alpha = 1.0f32;
                result::matmul(
                    handle,
                    plan.desc,
                    (&alpha) as *const f32 as *const _,
                    (&beta) as *const f32 as *const _,
                    pb as *const _, // operand swap: B first, as in `Self::bf16_into`
                    plan.la,
                    pa as *const _,
                    plan.lb,
                    pc as *const _,
                    plan.lc,
                    pd as *mut _,
                    plan.lc,
                    &plan.algo,
                    std::ptr::null_mut(),
                    0,
                    stream.cu_stream() as _,
                )
                .expect("cublasLt matmul bf16 -> f32");
            }
            true
        })
    }
}
