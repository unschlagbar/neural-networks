// Residual block / SwiGLU (cpu/block.rs): elementwise add, SwiGLU forward,
// in-place scale and sigmoid.

// Elementwise add: out = a + b. Used for the two residual adds and the grad
// accumulations that are plain sums (d_zn, d_z, dx).
extern "C" __global__ void add(float* out, const float* a, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// In-place accumulate: acc += b. The two-operand `add` needs a distinct output,
// so a running sum through it costs a fresh buffer per term (and, where the old
// buffer was rebound, dropped the previous one). This writes back into `acc`.
extern "C" __global__ void add_assign(float* acc, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) acc[i] += b[i];
}

// SwiGLU forward: mixed = SiLU(gate_pre) ⊙ value, SiLU(x) = x·σ(x). One thread per
// element of the [N, U] tensors. SiLU(gate_pre) is not stored: `swiglu_backward`
// recomputes it from `gate_pre` with this same expression, so the bits agree.
extern "C" __global__ void swiglu_forward(const float* gate_pre, const float* value,
                                          float* mixed, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gp = gate_pre[i];
    float ga = gp * stable_sigmoid(gp);
    mixed[i] = ga * value[i];
}

// `mixed` at the slab width. Its only readers are `lin_down`'s two GEMMs (forward
// and the dW half of backward), which take a bf16 operand — so writing it narrow
// here saves the cast each of them would otherwise do, and halves what the host
// offload moves for it.
extern "C" __global__ void swiglu_forward_slab(const float* gate_pre, const float* value,
                                               slab_t* mixed, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gp = gate_pre[i];
    float ga = gp * stable_sigmoid(gp);
    slab_st(mixed, i, ga * value[i]);
}

// Four consecutive slab elements per access, for the elementwise kernels that walk
// slabs four to a thread. `i` must be a multiple of 4 and the pointer aligned to
// SLAB4_ALIGN; the narrowing rounds as `slab_st` does, so the bits match it.
#ifdef SLAB_BF16
#define SLAB4_ALIGN 8ull
__device__ __forceinline__ float4 slab_ld4w(const slab_t* p, long long i) {
    uint2 w = *reinterpret_cast<const uint2*>(p + i);
    float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
    float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void slab_st4w(slab_t* p, long long i, float4 v) {
    __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
    uint2 w;
    w.x = *reinterpret_cast<unsigned*>(&a);
    w.y = *reinterpret_cast<unsigned*>(&b);
    *reinterpret_cast<uint2*>(p + i) = w;
}
#else
#define SLAB4_ALIGN 16ull
__device__ __forceinline__ float4 slab_ld4w(const slab_t* p, long long i) {
    return *reinterpret_cast<const float4*>(p + i);
}
__device__ __forceinline__ void slab_st4w(slab_t* p, long long i, float4 v) {
    *reinterpret_cast<float4*>(p + i) = v;
}
#endif
__device__ __forceinline__ bool slab4_ok(const void* p) {
    return ((unsigned long long)p & (SLAB4_ALIGN - 1)) == 0;
}

__device__ __forceinline__ float swiglu_mix(float gp, float v) {
    return gp * stable_sigmoid(gp) * v;
}

// `swiglu_forward_slab` with `gate_pre` and `value` at the slab width too, as the
// projections' GEMM epilogue writes them. Four elements per thread.
extern "C" __global__ void swiglu_forward_ss(const slab_t* gate_pre, const slab_t* value,
                                             slab_t* mixed, int n) {
    long long i = 4ll * (blockIdx.x * (long long)blockDim.x + threadIdx.x);
    if (i >= n) return;
    if (i + 4 <= n && slab4_ok(gate_pre) && slab4_ok(value) && slab4_ok(mixed)) {
        float4 g = slab_ld4w(gate_pre, i), v = slab_ld4w(value, i);
        slab_st4w(mixed, i, make_float4(swiglu_mix(g.x, v.x), swiglu_mix(g.y, v.y),
                                        swiglu_mix(g.z, v.z), swiglu_mix(g.w, v.w)));
        return;
    }
    for (long long j = i; j < i + 4 && j < n; ++j)
        slab_st(mixed, j, swiglu_mix(slab_ld(gate_pre, j), slab_ld(value, j)));
}

// mLSTM projections (cpu/mlstm.rs `project`)
// In-place multiply by a scalar (the k-projection's 1/√dqk scale).
extern "C" __global__ void scale_inplace(float* x, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

// In-place numerically-stable sigmoid (the o-gate projection).
extern "C" __global__ void sigmoid_inplace(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = stable_sigmoid(x[i]);
}

// mLSTM parallel/chunkwise core (cpu/mlstm.rs)
