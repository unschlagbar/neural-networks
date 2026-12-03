use super::*;
use cudarc::driver::{LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;

/// A `Gpu` plus the lock that serializes GPU tests; derefs to `Gpu`, so call sites
/// use it exactly like one. See [`test_gpu`] for why the lock exists.
pub(crate) struct TestGpu {
    gpu: Gpu,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl std::ops::Deref for TestGpu {
    type Target = Gpu;
    fn deref(&self) -> &Gpu {
        &self.gpu
    }
}

/// Shared test helper: a `Gpu` if the machine has one, else `None` (so GPU tests
/// self-skip on the dev box with no Nvidia card).
pub(crate) fn test_gpu() -> Option<TestGpu> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match Gpu::new() {
        Ok(gpu) => Some(TestGpu { gpu, _lock: lock }),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// End-to-end toolchain check: compile a trivial vector-add kernel with
/// NVRTC, upload two host vectors, launch, download, and verify the result.
#[test]
fn vector_add_roundtrip() {
    let Some(gpu) = test_gpu() else { return };

    const SRC: &str = r#"
extern "C" __global__ void vadd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
"#;
    let ptx = compile_ptx(SRC).expect("NVRTC compile");
    let module = gpu.context.load_module(ptx).expect("load module");
    let vadd = module.load_function("vadd").expect("load function");

    let n = 1024usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| (2 * i) as f32).collect();

    let da = gpu.stream.clone_htod(&a).unwrap();
    let db = gpu.stream.clone_htod(&b).unwrap();
    let mut dc = gpu.stream.alloc_zeros::<f32>(n).unwrap();

    let cfg = LaunchConfig::for_num_elems(n as u32);
    let n_i32 = n as i32;
    let mut launch = gpu.stream.launch_builder(&vadd);
    launch.arg(&da).arg(&db).arg(&mut dc).arg(&n_i32);
    unsafe { launch.launch(cfg) }.unwrap();

    let c = gpu.stream.clone_dtoh(&dc).unwrap();
    for i in 0..n {
        assert_eq!(c[i], a[i] + b[i], "mismatch at {i}");
    }
}
