//! NVRTC-compiled CUDA kernels for the backend op seam.

use std::collections::HashMap;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, LaunchConfig, PushKernelArg, sys};
use cudarc::nvrtc::{CompileOptions, compile_ptx, compile_ptx_with_opts};

/// The whole device source, as one translation unit.
const SRC: &str = concat!(
    include_str!("cuda/prelude.cu"),
    include_str!("cuda/common.cu"),
    include_str!("cuda/bf16_cast.cu"),
    include_str!("cuda/mma.cu"),
    include_str!("cuda/slstm_coop.cu"),
    include_str!("cuda/slstm_batched.cu"),
    include_str!("cuda/slstm_fused.cu"),
    include_str!("cuda/block.cu"),
    include_str!("cuda/mlstm_ops.cu"),
    include_str!("cuda/mlstm_fused.cu"),
    include_str!("cuda/kron.cu"),
);

/// Names of every kernel in [`SRC`], loaded into [`Kernels`].
const NAMES: &[&str] = &[
    "softcap_forward",
    "softcap_backward",
    "broadcast_row",
    "broadcast_row_resid",
    "add_col_sum",
    "add_col_sum_slab",
    "add_col_sum_dy_slab",
    "col_sum_part",
    "col_sum_part_slab",
    "col_sum_part_dy_slab",
    "col_sum_part_narrow",
    "add_col_sum_narrow",
    "embedding_gather",
    "embedding_scatter_add",
    "embedding_scatter_merge",
    "rms_norm_forward",
    "rms_norm_forward_slab",
    "rms_norm_backward",
    "rms_norm_backward_slab",
    "softmax_ce",
    "adamw",
    "adamw_arena_q8",
    "grad_sumsq_part",
    "grad_clip_scale",
    "quantize_blockwise",
    "concat_xh",
    "split_dxh",
    "slstm_cell_step",
    "slstm_cell_step_bwd",
    "slstm_pack_w",
    "slstm_pack_b",
    "slstm_unpack_dw",
    "slstm_unpack_db",
    "fill_const",
    "fill_rows",
    "fill_rows_mask",
    "state_slot_copy",
    "state_slot_copy3",
    "sum_accum",
    "add_assign",
    "slstm_gate_matvec",
    "slstm_gate_matvec_t",
    "slstm_step_fused",
    "slstm_step_fused_bwd",
    "add",
    "swiglu_forward",
    "swiglu_forward_slab",
    "swiglu_forward_ss",
    "swiglu_backward",
    "swiglu_backward_slab",
    "swiglu_backward_ss",
    "swiglu_backward_colsum",
    "scale_inplace",
    "sigmoid_inplace",
    "cumsum_logsig",
    "cumsum_logsig_block",
    "mul",
    "ogate_fwd",
    "ogate_fwd_slab",
    "headnorm_ogate_fwd",
    "headnorm_ogate_bwd",
    "slice_t",
    "slice_t_batch",
    "unslice_t",
    "unslice_t_batch",
    "row_dot_add",
    "group_dot_add",
    "mlstm_chunk_ab_bwd",
    "mlstm_chunk_ab_bwd_block",
    "ogate_bwd",
    "mlstm_dfc_dig",
    "revcumsum_dlogsig",
    "revcumsum_dlogsig_block",
    "mlstm_fw_gates",
    "mlstm_bw_dqn",
    "scatter_rows",
    "route_rows",
    "pack_rows",
    "unpack_rows",
    "masked_softmax_ce",
    "masked_softmax_ce_block",
    "kron_prep_fwd",
    "kron_pack",
    "kron_vd_dul",
    "kron_scan_fwd",
    "kron_scan_bwd",
    "kron_out_fwd",
    "kron_out_bwd",
];

/// Kernels launched through `cuLaunchKernelEx` ([`super::pdl`]), whose driver
/// handles [`Kernels::handle`] gives: the programmatic dependents and the scans
/// (the [`CLUSTER_NAMES`] too where they load).
const PDL_NAMES: &[&str] = &[
    "kron_chunk_out",
    "kron_bwd_post",
    "kron_entry_prods",
    "kron_scan_fwd",
    "kron_scan_bwd",
];

/// Kernels compiled with `MMA_TF32` against the real device arch — the ones that
/// issue `mma.sync` or `cp.async`, which do not exist at NVRTC's default target.

const MMA_NAMES: &[&str] = &[
    "kron_pack_mats",
    "kron_chunk_out",
    "kron_bwd_post",
    "kron_entry_prods",
    "mlstm_fw_dC_scan",
    "mlstm_fw_parallel",
    "mlstm_bw_dC_scan",
    "mlstm_bw_parallel",
];

/// Kernels of the arch module that need thread-block clusters (sm_90 on); absent
/// below, where callers take a single-block path.
const CLUSTER_NAMES: &[&str] = &["kron_scan_fwd_cl", "kron_scan_bwd_cl"];

/// Cooperative-launch kernels; need `<cooperative_groups.h>`, so they share the
/// bf16 module's include-path requirement.
const COOP_NAMES: &[&str] = &["slstm_fused_time", "slstm_fused_time_bwd", "slstm_batched_fwd", "slstm_batched_bwd"];

/// The throwaway shape [`COOP_NAMES`] is compiled at to prove it still builds. Small
/// enough to compile fast, and legal for both kernels' geometry contracts.
const COOP_CANARY: &[(&str, usize)] = &[
    ("SLSTM_H", 512),
    ("SLSTM_B", 1),
    ("SLSTM_RS", 256),
    ("SLSTM_NJ", 1),
    ("SLSTM_TH", 64),
    ("SLSTM_MMA", 1),
    ("SB_NJ", 16),
    ("SB_RPT", 1),
    ("SB_WSR", 256),
    ("SB_WSC", 512),
];

/// fp32 <-> bf16 casts. Need `<cuda_bf16.h>` only — a strictly smaller include
/// requirement than [`COOP_NAMES`], hence their own module: a machine that cannot
/// build the cooperative kernels can still store activations in bf16.
const BF16_NAMES: &[&str] = &["cast_f32_to_bf16", "cast_bf16_to_f32", "quantize_bf16_inplace"];

/// The CUDA headers NVRTC needs for bf16 and the cooperative kernels.
struct CudaIncludes {
    main: String,
}

impl CudaIncludes {
    /// The directory holding `cuda_bf16.h`, or `None` if it cannot be found.
    fn find() -> Option<Self> {
        if let Ok(d) = std::env::var("CUDA_INCLUDE_DIR")
            && std::path::Path::new(&d).join("cuda_bf16.h").is_file()
        {
            return Some(Self { main: d });
        }
        let mut roots: Vec<String> = Vec::new();
        if let Ok(home) = std::env::var("CUDA_HOME") {
            roots.push(format!("{home}/include"));
        }
        if let Ok(path) = std::env::var("CUDA_PATH") {
            roots.push(format!("{path}/include"));
        }
        roots.extend(
            [
                "/opt/cuda/include",
                "/usr/local/cuda/include",
                "/usr/include",
            ]
            .iter()
            .map(|s| s.to_string()),
        );
        roots
            .into_iter()
            .find(|d| std::path::Path::new(d).join("cuda_bf16.h").is_file())
            .map(|main| Self { main })
    }

    /// Extra directories needed alongside `main`.
    fn extra(&self) -> Vec<String> {
        let main = &self.main;
        let mut out = Vec::new();
        for cand in [
            format!("{main}/cccl"),
            "/usr/include/cccl".to_string(),
            "/usr/local/cuda/include/cccl".to_string(),
        ] {
            if std::path::Path::new(&cand)
                .join("cuda/std/type_traits")
                .is_file()
            {
                out.push(cand);
                break;
            }
        }
        out
    }

    /// `-I` options for `main` and then every extra directory.
    fn flags(&self) -> Vec<String> {
        std::iter::once(format!("-I{}", self.main))
            .chain(self.extra().iter().map(|d| format!("-I{d}")))
            .collect()
    }
}

/// All compiled kernels, held by name. Cloneable (each `CudaFunction` is an
/// `Arc`-backed handle) and cheap to look up.
/// A driver function handle, as cudarc's [`CudaFunction`] holds it.
#[derive(Clone, Copy)]
struct Handle(sys::CUfunction);

// SAFETY: a CUfunction is an immutable driver object, valid from any thread of the
// context, as cudarc's own `CudaFunction` is.
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}

impl Handle {
    /// The driver handle behind `f`, which cudarc keeps to itself: read off the node a
    /// launch of `f` leaves in a throwaway capture, which never runs.
    fn of(ctx: &Arc<CudaContext>, f: &CudaFunction) -> Result<Self, String> {
        let fail = |what: &str, r: sys::CUresult| format!("finding a kernel handle: {what}: {r:?}");
        let stream = ctx
            .new_stream()
            .map_err(|e| format!("finding a kernel handle: stream: {e:?}"))?;
        // More zero arguments than any kernel takes; a launch reads as many as it has.
        let zero = 0u64;
        let mut lb = stream.launch_builder(f);
        for _ in 0..64 {
            lb.arg(&zero);
        }
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the launch is only recorded into a graph that is destroyed unrun.
        unsafe {
            let mode = sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL;
            let r = sys::cuStreamBeginCapture_v2(stream.cu_stream(), mode);
            if r != sys::CUresult::CUDA_SUCCESS {
                return Err(fail("begin capture", r));
            }
            let launched = lb.launch(cfg);
            let mut graph: sys::CUgraph = std::ptr::null_mut();
            let r = sys::cuStreamEndCapture(stream.cu_stream(), &mut graph);
            if r != sys::CUresult::CUDA_SUCCESS {
                return Err(fail("end capture", r));
            }
            let mut node: sys::CUgraphNode = std::ptr::null_mut();
            let mut n = 1usize;
            let r = sys::cuGraphGetNodes(graph, &mut node, &mut n);
            let mut params: sys::CUDA_KERNEL_NODE_PARAMS = std::mem::zeroed();
            let r2 = if r == sys::CUresult::CUDA_SUCCESS && n == 1 {
                sys::cuGraphKernelNodeGetParams_v2(node, &mut params)
            } else {
                r
            };
            sys::cuGraphDestroy(graph);
            launched.map_err(|e| format!("finding a kernel handle: launch: {e:?}"))?;
            if r2 != sys::CUresult::CUDA_SUCCESS || n != 1 || params.func.is_null() {
                return Err(fail("kernel node", r2));
            }
            Ok(Self(params.func))
        }
    }
}


pub struct Kernels {
    funcs: std::collections::HashMap<&'static str, CudaFunction>,
    /// The driver handles of the [`PDL_NAMES`] that loaded.
    handles: HashMap<&'static str, Handle>,
    /// Whether [`COOP_NAMES`] were compiled (same include-path requirement as bf16).
    pub has_coop: bool,
    /// Whether [`BF16_NAMES`] were compiled, i.e. whether `<cuda_bf16.h>` was found.
    /// When false, bf16 activation storage is unavailable and callers stay fp32.
    pub has_bf16: bool,
    /// Whether the kernels were built with `-DSLAB_BF16`, i.e. whether the sLSTM's
    /// saved `zt`/`ot`/`h_prev` slabs are bf16 in global memory.
    pub slab_bf16: bool,
    /// Include flags the optional modules were compiled with, kept so the
    /// shape-specialized variants can reuse them. `None` if the headers were absent.
    coop_includes: Option<Vec<String>>,
    /// Device arch, for the same reason.
    arch: (i32, i32),
    /// Shape-specialized cooperative kernels, keyed by name and the `-D` shape they
    /// were built at.
    specialized: std::sync::Mutex<HashMap<SpecKey, Option<CudaFunction>>>,
    /// Shape-specialized fused mLSTM kernels, keyed by `(name, L, dqk, dhv, H)`.
    mlstm_spec: std::sync::Mutex<HashMap<MlstmSpecKey, CudaFunction>>,
}

/// A specialized cooperative kernel: its name and the `-D<name>=<value>` shape
/// constants it was compiled with, in the order the caller listed them.
type SpecKey = (&'static str, Vec<(&'static str, usize)>);

/// The shape constants a fused mLSTM kernel is built at. `kt`/`vt` are the head-dim
/// slice widths and are 0 for the two kernels that do not tile them, so a ΔC build
/// and a parallel build never share a cache slot.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MlstmSpec {
    pub l: usize,
    pub dqk: usize,
    pub dhv: usize,
    pub h: usize,
    pub threads: u32,
    /// `dqk` slice width; 0 for the kernels that do not tile it.
    pub kt: usize,
    /// `dhv` slice width; 0 for the kernels that do not tile it.
    pub vt: usize,
}

/// `(name, shape)` — what a specialized build is cached under.
pub type MlstmSpecKey = (&'static str, MlstmSpec);

impl Kernels {
    /// Compile [`SRC`] with NVRTC and load every kernel in [`NAMES`], plus — on a
    /// device that has tensor cores — the [`MMA_NAMES`] kernels.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, String> {
        let (major, minor) = ctx
            .compute_capability()
            .map_err(|e| format!("compute capability query failed: {e:?}"))?;
        if major < 8 {
            return Err(format!(
                "GPU training needs tensor cores (sm_80 or later); this device is sm_{major}{minor}"
            ));
        }

        let inc = CudaIncludes::find();
        let want_bf16 = inc.is_some();
        let base_opts = |bf16: bool| -> CompileOptions {
            let mut options = Vec::new();
            if bf16 {
                let inc = inc.as_ref().expect("checked is_some");
                options.push("-DSLAB_BF16=1".to_string());
                options.extend(inc.flags());
            }
            CompileOptions {
                options,
                ..Default::default()
            }
        };

        let mut slab_bf16 = want_bf16;
        let base = match want_bf16
            .then(|| compile_ptx_with_opts(SRC, base_opts(true)))
            .and_then(|r| r.ok())
        {
            Some(ptx) => ptx,
            None => {
                if want_bf16 {
                    eprintln!("bf16 slab storage unavailable (NVRTC); falling back to fp32");
                }
                slab_bf16 = false;
                compile_ptx(SRC).map_err(|e| format!("NVRTC compile failed: {e:?}"))?
            }
        };
        let base = ctx
            .load_module(base)
            .map_err(|e| format!("load_module failed: {e:?}"))?;

        let mut funcs = HashMap::new();
        let mut handles = HashMap::new();
        for &name in NAMES {
            let f = base
                .load_function(name)
                .map_err(|e| format!("load_function {name} failed: {e:?}"))?;
            funcs.insert(name, f);
        }

        {
            let mut options = vec![
                format!("--gpu-architecture=compute_{major}{minor}"),
                "-DMMA_TF32=1".to_string(),
            ];
            // Source lines for a profiler's per-line counters.
            if std::env::var_os("KERNEL_LINEINFO").is_some() {
                options.push("--generate-line-info".to_string());
            }
            if slab_bf16 {
                let inc = inc.as_ref().expect("slab_bf16 implies an include dir");
                options.push("-DSLAB_BF16=1".to_string());
                options.extend(inc.flags());
            }
            let opts = CompileOptions {
                options,
                ..Default::default()
            };
            let ptx = compile_ptx_with_opts(SRC, opts)
                .map_err(|e| format!("NVRTC compile (mma) failed: {e:?}"))?;
            let module = ctx
                .load_module(ptx)
                .map_err(|e| format!("load_module (mma) failed: {e:?}"))?;
            for &name in MMA_NAMES {
                let f = module
                    .load_function(name)
                    .map_err(|e| format!("load_function {name} failed: {e:?}"))?;
                funcs.insert(name, f);
            }
            for &name in PDL_NAMES {
                handles.insert(name, Handle::of(ctx, &funcs[name])?);
            }
            if major >= 9 {
                for &name in CLUSTER_NAMES {
                    let f = module
                        .load_function(name)
                        .map_err(|e| format!("load_function {name} failed: {e:?}"))?;
                    handles.insert(name, Handle::of(ctx, &f)?);
                    funcs.insert(name, f);
                }
            }
        }

        let mut has_coop = false;
        let mut has_bf16 = false;
        let mut coop_includes: Option<Vec<String>> = None;
        if let Some(inc) = CudaIncludes::find() {
            coop_includes = Some(inc.flags());
            let extra = inc.extra();
            let mut compile_module = |define: &str,
                                      shape: &[(&str, usize)],
                                      names: &[&'static str],
                                      keep: bool|
             -> bool {
                let mut options = vec![
                    format!("--gpu-architecture=compute_{major}{minor}"),
                    format!("-D{define}=1"),
                    format!("-I{}", inc.main),
                ];
                options.extend(shape.iter().map(|(k, v)| format!("-D{k}={v}")));
                if slab_bf16 {
                    options.push("-DSLAB_BF16=1".to_string());
                }
                options.extend(extra.iter().map(|d| format!("-I{d}")));
                let opts = CompileOptions {
                    options,
                    ..Default::default()
                };
                match compile_ptx_with_opts(SRC, opts)
                    .map_err(|e| format!("{e:?}"))
                    .and_then(|ptx| ctx.load_module(ptx).map_err(|e| format!("{e:?}")))
                {
                    Ok(module) => {
                        let mut loaded = Vec::new();
                        for &name in names {
                            match module.load_function(name) {
                                Ok(f) => loaded.push((name, f)),
                                Err(e) => {
                                    eprintln!("{define}: kernel {name} unavailable: {e:?}");
                                    return false;
                                }
                            }
                        }
                        if keep {
                            funcs.extend(loaded);
                        }
                        true
                    }
                    Err(e) => {
                        eprintln!("{define}: kernels unavailable (NVRTC): {e}");
                        false
                    }
                }
            };
            has_bf16 = compile_module("BF16_CAST", &[], BF16_NAMES, true);
            has_coop = compile_module("COOP_KERNELS", COOP_CANARY, COOP_NAMES, false);
        }

        Ok(Self {
            funcs,
            handles,
            has_bf16,
            slab_bf16,
            has_coop,
            coop_includes,
            arch: (major, minor),
            specialized: std::sync::Mutex::new(HashMap::new()),
            mlstm_spec: std::sync::Mutex::new(HashMap::new()),
        })
    }

    /// A fused mLSTM kernel with `(L, dqk, dhv, H)` baked in as compile-time
    /// constants, compiled on first request for a shape and cached. The host sizes
    /// shared memory and blocks for exactly this build, so there is no fallback.
    pub fn mlstm_specialized(
        &self,
        ctx: &Arc<CudaContext>,
        name: &'static str,
        spec: MlstmSpec,
    ) -> CudaFunction {
        let mut cache = self.mlstm_spec.lock().expect("mlstm kernel cache");
        let key = (name, spec);
        if let Some(hit) = cache.get(&key) {
            return hit.clone();
        }
        let (major, minor) = self.arch;
        let MlstmSpec {
            l,
            dqk,
            dhv,
            h,
            threads,
            kt,
            vt,
        } = spec;
        let mut options = vec![
            format!("--gpu-architecture=compute_{major}{minor}"),
            "-DMMA_TF32=1".to_string(),
            "-DMLSTM_SPEC=1".to_string(),
            format!("-DMLSTM_L={l}"),
            format!("-DMLSTM_DQK={dqk}"),
            format!("-DMLSTM_DHV={dhv}"),
            format!("-DMLSTM_H={h}"),
            format!("-DMLSTM_THREADS={}", threads.max(1)),
        ];
        if kt > 0 {
            options.push(format!("-DMLSTM_KT={kt}"));
        }
        if vt > 0 {
            options.push(format!("-DMLSTM_VT={vt}"));
        }
        // Same slab width as every other module — see `load`.
        if self.slab_bf16 {
            options.push("-DSLAB_BF16=1".to_string());
            if let Some(inc) = CudaIncludes::find() {
                options.extend(inc.flags());
            }
        }
        let built = compile_ptx_with_opts(
            SRC,
            CompileOptions {
                options,
                ..Default::default()
            },
        )
        .map_err(|e| format!("{e:?}"))
        .and_then(|ptx| ctx.load_module(ptx).map_err(|e| format!("{e:?}")))
        .and_then(|m| m.load_function(name).map_err(|e| format!("{e:?}")));
        let f = built.unwrap_or_else(|e| panic!("mlstm specialized {name} ({spec:?}): {e}"));
        cache.insert(key, f.clone());
        f
    }

    /// A cooperative kernel specialized to `(h, b)`, or `None` to use the generic
    /// one. Compiles on first request for a shape and caches the result — including
    /// a cached *failure*, so a shape that cannot be specialized is not retried on
    /// every call.
    pub fn specialized(
        &self,
        ctx: &Arc<CudaContext>,
        name: &'static str,
        shape: &[(&'static str, usize)],
    ) -> Option<CudaFunction> {
        let includes = self.coop_includes.as_ref()?;
        let mut cache = self.specialized.lock().ok()?;
        let key: SpecKey = (name, shape.to_vec());
        if let Some(hit) = cache.get(&key) {
            return hit.clone();
        }
        let (major, minor) = self.arch;
        let mut options = vec![
            format!("--gpu-architecture=compute_{major}{minor}"),
            "-DCOOP_KERNELS=1".to_string(),
        ];
        options.extend(shape.iter().map(|(k, v)| format!("-D{k}={v}")));
        if self.slab_bf16 {
            options.push("-DSLAB_BF16=1".to_string());
        }
        options.extend(includes.iter().cloned());
        let built = compile_ptx_with_opts(
            SRC,
            CompileOptions {
                options,
                ..Default::default()
            },
        )
        .map_err(|e| format!("{e:?}"))
        .and_then(|ptx| ctx.load_module(ptx).map_err(|e| format!("{e:?}")))
        .and_then(|m| m.load_function(name).map_err(|e| format!("{e:?}")));
        let f = match built {
            Ok(f) => Some(f),
            Err(e) => {
                eprintln!("specialized {name} {shape:?} unavailable: {e}");
                None
            }
        };
        cache.insert(key, f.clone());
        f
    }

    /// A kernel that may be absent on this device, such as [`CLUSTER_NAMES`].
    pub fn try_get(&self, name: &str) -> Option<CudaFunction> {
        self.funcs.get(name).cloned()
    }

    /// The driver handle of one of the [`PDL_NAMES`], for
    /// [`Gpu::launch_pdl`](super::Gpu::launch_pdl). It is the handle behind
    /// [`get`](Self::get)'s function, so attributes set on that apply.
    pub fn handle(&self, name: &str) -> Option<sys::CUfunction> {
        self.handles.get(name).map(|h| h.0)
    }

    /// Look up a kernel by name (panics if it was not in [`NAMES`]).
    pub fn get(&self, name: &str) -> CudaFunction {
        self.funcs
            .get(name)
            .unwrap_or_else(|| panic!("unknown kernel {name}"))
            .clone()
    }
}
