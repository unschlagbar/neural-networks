// None of this is in an mLSTM kernel specialized to its shape (`MLSTM_SPEC`, see
// `Kernels::mlstm_specialized`): that module builds one kernel, and the Kron
// templates would otherwise make every such build several times slower.
#if !MLSTM_SPEC
// KronLSTM (NX-AI, arXiv 2610.26834): a matrix memory written by the gated
// Kronecker delta rule. Per head, with S [dk, dv] (rows are key dims), unit-norm
// q, k, v (SiLU'd first in the `_silu` kernels, as the reference does), per-key
// log decay g, erase gate β and write gate c:
//   S' = diag(exp g) S,  y = kᵀ S' v,  u = c - β y,  S_next = S' + u k vᵀ,  h = qᵀ S_next
// (`naive_recurrent_kronlstm` in fla/ops/kronlstm/naive.py with ‖v‖ = 1, decoupled
// erase, no target scale). No normalizer, no stabilizer.
//
// Training runs it chunkwise (fla/ops/kronlstm/README.md). In a chunk of L steps
// entered with S0, with G the in-chunk cumulative log decay and γ_t = exp(G_t):
//   (I + diag(β) strict(Akk ⊙ Avv)) u = c - β ⊙ p,   p_t = (γ_t ⊙ k_t)ᵀ S0 v_t
//   h_t = (γ_t ⊙ q_t)ᵀ S0 + Σ_{j<=t} Aqk_tj u_j v_j
//   S_L = diag(γ_L) S0 + Σ_t (γ_L / γ_t ⊙ k_t)(u_t v_t)ᵀ
// with Akk_tj = Σ_d k_td k_jd γ_td/γ_jd, Avv_tj = v_t·v_j, Aqk_tj = Σ_d q_td k_jd γ_td/γ_jd.
// Only the hand-over of S between chunks is sequential.
//
// A document reset is a row whose log decay is KRON_RESET: it starts a new segment
// of its chunk, and every term that would carry state across a segment border is 0.
//
// Layout of one row of `xh`: q ‖ k ‖ v ‖ o, each H·dh wide. `bc` holds the β and c
// logits, `[rows, 2H]`. Row n = b·T + t. The packed copy `pk` is `[4, B·H, T, dh]`:
// unit q, k, v and G. Per-(b, h) step scalars (`u`, `p`, ...) are `[B·H, T]`.

#define KRON_NORM_EPS 1e-6f
#define KRON_RESET -1e29f
// The widest head, `KRON_MAX_DH` in kron.rs.
#define KRON_MAX_DH 128

__device__ __forceinline__ float kron_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float kron_softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

// The activation on the raw q, k, v projections before their L2 norm: SiLU in the
// `_silu` kernels, none in the others (checkpoints trained without it). SiLU(0) = 0
// keeps padding 0.
template <bool SILU>
__device__ __forceinline__ float kron_act(float x) {
    return SILU ? x / (1.0f + __expf(-x)) : x;
}

// d kron_act / dx at the raw projection x.
template <bool SILU>
__device__ __forceinline__ float kron_act_grad(float x) {
    if (!SILU) return 1.0f;
    float s = 1.0f / (1.0f + __expf(-x));
    return s * (1.0f + x * (1.0f - s));
}

// The two entry points of a kernel templated on SILU (`name##_t`): `name` without the
// activation, `name_silu` with it. `bounds` is its `__launch_bounds__`, or empty.
#define KRON_SILU_KERNELS(name, bounds, params, args)                                     \
    extern "C" __global__ void bounds name params { name##_t<false> args; }               \
    extern "C" __global__ void bounds name##_silu params { name##_t<true> args; }

__device__ __forceinline__ float kron_warp_sum(float x) {
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

// Stores into `p [i]`, an f32 array or, with `bf`, a bf16 one (for a GEMM that reads
// it so, without a cast of its own).
__device__ __forceinline__ void kron_put(float* p, long long i, float v, int bf) {
    if (bf) ((__nv_bfloat16*)p)[i] = __float2bfloat16(v);
    else p[i] = v;
}

// `kron_put` of four, `i` a multiple of 4 and `p` 16-byte aligned.
__device__ __forceinline__ void kron_put4(float* p, long long i, float4 v, int bf) {
    if (bf) {
        __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
        uint2 w = make_uint2(*(unsigned*)&a, *(unsigned*)&b);
        *(uint2*)((__nv_bfloat16*)p + i) = w;
    } else
        *(float4*)(p + i) = v;
}

// Inverse L2 norms of the activated q, k, v per (row, head) into `invn [rows, 3H]` (skipped when
// it is null), and the log decay g = -exp(a_log[h]) · softplus(fpre) into
// `g [rows, H·dh]`, or `reset_g` on the rows whose `mask` entry is set (a null mask
// marks none). One warp per (row, head).
template <bool SILU>
__device__ __forceinline__ void kron_prep_fwd_t(
    const float* __restrict__ xh, const float* __restrict__ fpre, const float* __restrict__ a_log,
    const int* __restrict__ mask, float* __restrict__ invn, float* __restrict__ g, int rows, int H,
    int dh, float reset_g) {
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (w >= rows * H) return;
    int n = w / H, h = w - n * H, d = H * dh;
    if (invn) {
        const float* row = xh + (long long)n * 4 * d + h * dh;
        float sq = 0.0f, sk = 0.0f, sv = 0.0f;
        for (int e = lane; e < dh; e += 32) {
            float q = kron_act<SILU>(row[e]), k = kron_act<SILU>(row[d + e]),
                  v = kron_act<SILU>(row[2 * d + e]);
            sq += q * q;
            sk += k * k;
            sv += v * v;
        }
        sq = kron_warp_sum(sq);
        sk = kron_warp_sum(sk);
        sv = kron_warp_sum(sv);
        if (lane == 0) {
            float* o = invn + (long long)n * 3 * H;
            o[h] = rsqrtf(sq + KRON_NORM_EPS);
            o[H + h] = rsqrtf(sk + KRON_NORM_EPS);
            o[2 * H + h] = rsqrtf(sv + KRON_NORM_EPS);
        }
    }
    float a = expf(a_log[h]);
    long long base = (long long)n * d + h * dh;
    if (mask && mask[n])
        for (int e = lane; e < dh; e += 32) g[base + e] = reset_g;
    else
        for (int e = lane; e < dh; e += 32) g[base + e] = -a * kron_softplus(fpre[base + e]);
}

KRON_SILU_KERNELS(kron_prep_fwd, ,
                  (const float* __restrict__ xh, const float* __restrict__ fpre,
                   const float* __restrict__ a_log, const int* __restrict__ mask,
                   float* __restrict__ invn, float* __restrict__ g, int rows, int H, int dh,
                   float reset_g),
                  (xh, fpre, a_log, mask, invn, g, rows, H, dh, reset_g))


// Kernels over chunks take 256 threads, and chunks are at most 64 steps.
#define KRON_TILE 16
#define KRON_MAXT 4
#define KRON_ROWS 8

// Segment index of each of the chunk's L rows into `seg` (shared): the number of
// resets at or before the row. Ends with a barrier.
__device__ __forceinline__ void kron_segments(const float* __restrict__ g, long long n0, int d,
                                              int L, int* seg) {
    if (threadIdx.x < 32) {
        int l = threadIdx.x;
        bool f0 = l < L && g[(n0 + l) * d] <= KRON_RESET;
        bool f1 = l + 32 < L && g[(n0 + l + 32) * d] <= KRON_RESET;
        unsigned m0 = __ballot_sync(0xffffffffu, f0), m1 = __ballot_sync(0xffffffffu, f1);
        unsigned le = 0xffffffffu >> (31 - l);
        if (l < L) seg[l] = __popc(m0 & le);
        if (l + 32 < L) seg[l + 32] = __popc(m0) + __popc(m1 & le);
    }
    __syncthreads();
}

__device__ __forceinline__ bool kron_aligned(const void* p, int n) {
    return ((size_t)p & (size_t)(n - 1)) == 0;
}

__device__ __forceinline__ float kron_quad_sum(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    return x + __shfl_xor_sync(0xffffffffu, x, 2);
}

__device__ __forceinline__ float kron_row16_sum(float x) {
    for (int o = 8; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

// Where the packed row `t` of tensor `which` (0 q, 1 k, 2 v, 3 G) of `bh` starts.
__device__ __forceinline__ long long kron_pk(int which, int BH, int bh, int T, int t, int dh) {
    return ((long long)(which * BH + bh) * T + t) * dh;
}

// Chunk `c`'s `[Lc, Lc]` matrix in plane `p` of the pair matrices
// `[planes, B·H, chunks, Lc, Lc]`.
__device__ __forceinline__ const float* kron_plane(const float* m, int p, int BH, int bh, int c,
                                                   int nc, int Lc) {
    return m + (((long long)p * BH + bh) * nc + c) * Lc * Lc;
}

// The packed copy: unit q, k, v (from `invn`) and the in-chunk inclusive cumsum of g,
// a reset row adding 0. With `epk` (`[3, B·H, T, dh]`, the layout of `pk`) also the
// scans' decayed keys and queries: E1 = γ ⊙ k and E3 = γ ⊙ q on the chunk's first
// segment, E2 = γ_L/γ ⊙ k on its last, 0 elsewhere. The plane the scan's bilinear
// reads (E1 for the forward, E2 for the backward) is stored dims-major within its
// chunk, `[dh, L]`; the forward has no E3. Grid (B·H, chunks).
template <bool SILU>
__device__ __forceinline__ void kron_pack_t(
    const float* __restrict__ xh, const float* __restrict__ invn, const float* __restrict__ g,
    float* __restrict__ pk, float* __restrict__ epk, int bwd, int B, int T, int H, int dh, int C) {
    __shared__ int seg[64];
    __shared__ float Gs[64 * 128];
    int bh = blockIdx.x, b = bh / H, h = bh - b * H, BH = B * H, d = H * dh;
    int t0 = blockIdx.y * C, L = min(C, T - t0);
    long long n0 = (long long)b * T + t0;
    for (int i = threadIdx.x; i < L * dh; i += blockDim.x) {
        int t = i / dh, e = i - t * dh;
        float gv = g[(n0 + t) * d + h * dh + e];
        Gs[i] = gv > KRON_RESET ? gv : 0.0f;
    }
    if (epk) kron_segments(g, n0, d, L, seg);
    else __syncthreads();
    for (int e = threadIdx.x; e < dh; e += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < L; t++) Gs[t * dh + e] = acc += Gs[t * dh + e];
    }
    __syncthreads();
    int last = L - 1;
    for (int i = threadIdx.x; i < L * dh; i += blockDim.x) {
        int t = i / dh, e = i - t * dh;
        long long n = n0 + t;
        const float* row = xh + n * 4 * d + h * dh;
        const float* nr = invn + n * 3 * H;
        float q = kron_act<SILU>(row[e]) * nr[h], k = kron_act<SILU>(row[d + e]) * nr[H + h];
        float gt = Gs[i];
        long long at = kron_pk(0, BH, bh, T, t0, dh) + i;
        pk[at] = q;
        pk[kron_pk(1, BH, bh, T, t0, dh) + i] = k;
        pk[kron_pk(2, BH, bh, T, t0, dh) + i] = kron_act<SILU>(row[2 * d + e]) * nr[2 * H + h];
        pk[kron_pk(3, BH, bh, T, t0, dh) + i] = gt;
        if (!epk) continue;
        bool first = seg[t] == 0, tail = seg[t] == seg[last];
        float gm = __expf(gt);
        if (bwd) {
            epk[at] = first ? gm * k : 0.0f;
            epk[kron_pk(2, BH, bh, T, t0, dh) + i] = first ? gm * q : 0.0f;
        } else {
            epk[kron_pk(1, BH, bh, T, t0, dh) + i] = tail ? __expf(Gs[last * dh + e] - gt) * k : 0.0f;
        }
    }
    if (!epk) return;
    // The dims-major plane, steps fastest so the stores coalesce; k is read back.
    __syncthreads();
    const float* K = pk + kron_pk(1, BH, bh, T, t0, dh);
    float* out = epk + kron_pk(bwd ? 1 : 0, BH, bh, T, t0, dh);
    float rl = 1.0f / L;
    for (int i = threadIdx.x; i < L * dh; i += blockDim.x) {
        int e = (int)(((float)i + 0.5f) * rl), t = i - e * L;
        float k = K[t * dh + e], gt = Gs[t * dh + e];
        bool keep = bwd ? seg[t] == seg[last] : seg[t] == 0;
        out[i] = keep ? __expf(bwd ? Gs[last * dh + e] - gt : gt) * k : 0.0f;
    }
}

KRON_SILU_KERNELS(kron_pack, ,
                  (const float* __restrict__ xh, const float* __restrict__ invn,
                   const float* __restrict__ g, float* __restrict__ pk, float* __restrict__ epk,
                   int bwd, int B, int T, int H, int dh, int C),
                  (xh, invn, g, pk, epk, bwd, B, T, H, dh, C))

// The backward's pair matrix Vd_tj = v_j · dout_t (j <= t, 0 above) into
// `vd [B·H, chunks, Lc, Lc]`, and the readout's share of du,
// dul_j = Σ_{t>=j} Aqk_tj Vd_tj, into `dul [B·H, T]`. Grid (B·H, chunks); 16 x 16
// threads own steps ty + 16i by tx + 16k, the rows staged 32 dims at a time, each
// slab loaded into registers while the one before it is multiplied, four dims to a
// load where the shapes allow. The thread's Aq entries load first, under the product.
extern "C" __global__ void kron_vd_dul(const float* __restrict__ pk,
                                       const float* __restrict__ dytil,
                                       const float* __restrict__ mats, float* __restrict__ vdo,
                                       float* __restrict__ dul, int B, int T, int H, int dh,
                                       int C) {
    extern __shared__ float sm[];
    const int ES = 32, XS = ES + 1;
    int bh = blockIdx.x, b = bh / H, h = bh - b * H, BH = B * H, d = H * dh, c = blockIdx.y;
    int nc = gridDim.y, t0 = c * C, L = min(C, T - t0), Lc = min(C, T), tid = threadIdx.x;
    int ty = tid >> 4, tx = tid & 15, lane = tid & 31, warp = tid >> 5;
    float* Vs = sm;               // [64, 33]
    float* Ds = Vs + 64 * XS;     // [64, 33]
    float* red = Ds + 64 * XS;    // [8, 64]: dul by warp
    long long n0 = (long long)b * T + t0;
    const float* V = pk + kron_pk(2, BH, bh, T, t0, dh);
    const float* Dy = dytil + n0 * d + h * dh;
    const float* Aq = kron_plane(mats, 0, BH, bh, c, nc, Lc);
    float aq[KRON_MAXT][KRON_MAXT];
#pragma unroll
    for (int i = 0; i < KRON_MAXT; i++)
#pragma unroll
        for (int k = 0; k < KRON_MAXT; k++) {
            int t = ty + 16 * i, j = tx + 16 * k;
            aq[i][k] = t < L && j <= t ? Aq[t * Lc + j] : 0.0f;
        }
    bool vq = (dh & 3) == 0 && kron_aligned(pk, 16) && kron_aligned(dytil, 16);
    auto ld4 = [&](const float* p, bool ok, int n) {
        float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (!ok) return z;
        if (vq) return *(const float4*)p;
        return make_float4(p[0], n > 1 ? p[1] : 0.0f, n > 2 ? p[2] : 0.0f, n > 3 ? p[3] : 0.0f);
    };
    // Four dims at (r, w) of the slab for tid and tid + 256.
    float4 fv[2], fd[2];
    auto fetch = [&](int e0) {
#pragma unroll
        for (int u = 0; u < 2; u++) {
            int q = tid + 256 * u, r = q >> 3, e = e0 + (q & 7) * 4;
            bool ok = r < L && e < dh;
            fv[u] = ld4(V + r * dh + e, ok, dh - e);
            fd[u] = ld4(Dy + (long long)r * d + e, ok, dh - e);
        }
    };
    float acc[KRON_MAXT][KRON_MAXT] = {};
    fetch(0);
    for (int e0 = 0; e0 < dh; e0 += ES) {
        int EW = min(ES, dh - e0);
#pragma unroll
        for (int u = 0; u < 2; u++) {
            int q = tid + 256 * u, r = q >> 3, w = (q & 7) * 4;
            float* vs = Vs + r * XS + w;
            float* ds = Ds + r * XS + w;
            vs[0] = fv[u].x, vs[1] = fv[u].y, vs[2] = fv[u].z, vs[3] = fv[u].w;
            ds[0] = fd[u].x, ds[1] = fd[u].y, ds[2] = fd[u].z, ds[3] = fd[u].w;
        }
        __syncthreads();
        if (e0 + ES < dh) fetch(e0 + ES);
        for (int w = 0; w < EW; w++) {
            float dt[KRON_MAXT], vj[KRON_MAXT];
#pragma unroll
            for (int i = 0; i < KRON_MAXT; i++) {
                dt[i] = Ds[(ty + 16 * i) * XS + w];
                vj[i] = Vs[(tx + 16 * i) * XS + w];
            }
#pragma unroll
            for (int i = 0; i < KRON_MAXT; i++)
#pragma unroll
                for (int k = 0; k < KRON_MAXT; k++) acc[i][k] += dt[i] * vj[k];
        }
        __syncthreads();
    }
    float* out = vdo + ((long long)bh * nc + c) * Lc * Lc;
    float part[KRON_MAXT] = {};
#pragma unroll
    for (int i = 0; i < KRON_MAXT; i++)
#pragma unroll
        for (int k = 0; k < KRON_MAXT; k++) {
            int t = ty + 16 * i, j = tx + 16 * k;
            float x = j <= t ? acc[i][k] : 0.0f;
            if (t < L && j < L) out[t * Lc + j] = x;
            part[k] += aq[i][k] * x;
        }
    // The warp's two rows of ty share each column: fold them, then the warps.
#pragma unroll
    for (int k = 0; k < KRON_MAXT; k++) {
        float x = part[k] + __shfl_xor_sync(0xffffffffu, part[k], 16);
        if (lane < 16) red[warp * 64 + tx + 16 * k] = x;
    }
    __syncthreads();
    if (tid < L) {
        float x = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; w++) x += red[w * 64 + tid];
        dul[(long long)bh * T + t0 + tid] = x;
    }
}

// Row stride of the scans' staged v and dout rows: dh rounded up to 4 and kept off a
// multiple of 8, so 16 consecutive rows at one column fall in distinct bank groups.
__device__ __forceinline__ int kron_vs(int dh) {
    int v = (dh + 3) & ~3;
    return v % 8 ? v : v + 4;
}

// `i / n` for `i < 2^20`, from `rcp = 1 / n` (n <= 2^10).
__device__ __forceinline__ int kron_div(int i, float rcp) { return (int)(((float)i + 0.5f) * rcp); }

// The scans split a head's state by key rows over a cluster of KRON_CLUSTER blocks
// where the device has clusters (sm_90 on), else run it in one block. Each block
// owns rows [e0, e0 + R) of the state; the steps' sums over all rows are the one
// exchange between them per chunk.
#define KRON_CLUSTER 4
// 16-row groups of a cluster block's share of the widest head.
#define KRON_CL_NR ((128 / KRON_CLUSTER + 15) / 16)

__device__ __forceinline__ unsigned kron_cluster_rank() {
    unsigned r = 0;
#if __CUDA_ARCH__ >= 900
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
#endif
    return r;
}

// Barrier over the cluster, ordering shared-memory writes before it with reads
// after it in every block of the cluster.
__device__ __forceinline__ void kron_cluster_sync() {
#if __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.arrive.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
#endif
}

// `*p` in the shared memory of cluster block `rank`.
__device__ __forceinline__ float kron_ld_cluster(const float* p, unsigned rank) {
    float v = 0.0f;
#if __CUDA_ARCH__ >= 900
    unsigned a = (unsigned)__cvta_generic_to_shared(p), r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
    asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r) : "memory");
#endif
    return v;
}

// `out[t] = Σ_v (Σ_{e<R} kx[t, e] M[e, v]) w[t, v]` for the chunk's L rows into
// `out` (shared), the 256 threads as 16 x 16 owning rows ty + 16i and columns
// tx + 16k. `kx` is `[L, R]`, `M` `[R, dh]`. Ends with a barrier.
template <int NE>
__device__ __forceinline__ void kron_rows_bilinear(const float* kx, const float* M, const float* w,
                                                   long long wrow, int L, int R, int dh,
                                                   float* out) {
    int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
    float acc[KRON_MAXT][NE];
#pragma unroll
    for (int i = 0; i < KRON_MAXT; i++)
#pragma unroll
        for (int k = 0; k < NE; k++) acc[i][k] = 0.0f;
    for (int e = 0; e < R; e++) {
        float a[KRON_MAXT], s[NE];
#pragma unroll
        for (int i = 0; i < KRON_MAXT; i++) {
            int t = ty + 16 * i;
            a[i] = t < L ? kx[t * R + e] : 0.0f;
        }
#pragma unroll
        for (int k = 0; k < NE; k++) {
            int v = tx + 16 * k;
            s[k] = v < dh ? M[e * dh + v] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < KRON_MAXT; i++)
#pragma unroll
            for (int k = 0; k < NE; k++) acc[i][k] += a[i] * s[k];
    }
#pragma unroll
    for (int i = 0; i < KRON_MAXT; i++) {
        int t = ty + 16 * i;
        float x = 0.0f;
        if (t < L)
#pragma unroll
            for (int k = 0; k < NE; k++) {
                int v = tx + 16 * k;
                if (v < dh) x += acc[i][k] * w[t * wrow + v];
            }
        x = kron_row16_sum(x);
        if (tx == 0 && t < L) out[t] = x;
    }
    __syncthreads();
}

// `out[t] = Σ_v (Σ_{e<R} kxT[e, t] M[e, v]) w[t, v]` for the chunk's L steps into
// `out` (shared): this block's share, for `kron_cluster_reduce`, whose barrier
// orders it. `kxT` is `[R, Lc]`, `M` `[R, dh]`, `w` `[L, ws]`. 16 x 16 threads own
// steps ty + 16i by dims tx + 16k.
template <int NE>
__device__ __forceinline__ void kron_bilinear(const float* kxT, const float* M, const float* w,
                                              int ws, int L, int Lc, int R, int dh, float* out) {
    int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
    float acc[KRON_MAXT][NE];
#pragma unroll
    for (int i = 0; i < KRON_MAXT; i++)
#pragma unroll
        for (int k = 0; k < NE; k++) acc[i][k] = 0.0f;
#pragma unroll 2
    for (int e = 0; e < R; e++) {
        float a[KRON_MAXT], m[NE];
#pragma unroll
        for (int i = 0; i < KRON_MAXT; i++) a[i] = ty + 16 * i < L ? kxT[e * Lc + ty + 16 * i] : 0.0f;
#pragma unroll
        for (int k = 0; k < NE; k++) m[k] = tx + 16 * k < dh ? M[e * dh + tx + 16 * k] : 0.0f;
#pragma unroll
        for (int i = 0; i < KRON_MAXT; i++)
#pragma unroll
            for (int k = 0; k < NE; k++) acc[i][k] += a[i] * m[k];
    }
#pragma unroll
    for (int i = 0; i < KRON_MAXT; i++) {
        int t = ty + 16 * i;
        float x = 0.0f;
        if (t < L)
#pragma unroll
            for (int k = 0; k < NE; k++)
                if (tx + 16 * k < dh) x += acc[i][k] * w[t * ws + tx + 16 * k];
        x = kron_row16_sum(x);
        if (tx == 0 && t < L) out[t] = x;
    }
}

// `acc += Σ_t kx[t, :]ᵀ w[t, :]` over the thread's `[e, v]` entries of an `[R, dh]`
// matrix (16 x 16 threads, rows ty + 16i, columns tx + 16k). `kx` is `[L, R]`.
// With `scale`, row t of `kx` counts `scale[t]` times.
template <int NR, int NE>
__device__ __forceinline__ void kron_rank_update(float (&acc)[NR][NE], const float* kx,
                                                 const float* w, long long wrow, int L, int R,
                                                 int dh, const float* scale = nullptr) {
    int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
    for (int t = 0; t < L; t++) {
        float a[NR], s[NE], sc = scale ? scale[t] : 1.0f;
#pragma unroll
        for (int i = 0; i < NR; i++) {
            int e = ty + 16 * i;
            a[i] = e < R ? kx[t * R + e] * sc : 0.0f;
        }
#pragma unroll
        for (int k = 0; k < NE; k++) {
            int v = tx + 16 * k;
            s[k] = v < dh ? w[t * wrow + v] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < NR; i++)
#pragma unroll
            for (int k = 0; k < NE; k++) acc[i][k] += a[i] * s[k];
    }
}

// `acc` starts as `diag(γ) M`, γ_e = exp(glast[e]), or 0 when `keep` is false.
template <int NR, int NE>
__device__ __forceinline__ void kron_decayed(float (&acc)[NR][NE], const float* M,
                                             const float* __restrict__ glast, bool keep, int R,
                                             int dh) {
    int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
#pragma unroll
    for (int i = 0; i < NR; i++) {
        int e = ty + 16 * i;
        float gl = keep && e < R ? __expf(glast[e]) : 0.0f;
#pragma unroll
        for (int k = 0; k < NE; k++) {
            int v = tx + 16 * k;
            acc[i][k] = gl != 0.0f && v < dh ? gl * M[e * dh + v] : 0.0f;
        }
    }
}

template <int NR, int NE>
__device__ __forceinline__ void kron_store_tile(const float (&acc)[NR][NE], float* M, int R,
                                                int dh) {
    int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
#pragma unroll
    for (int i = 0; i < NR; i++)
#pragma unroll
        for (int k = 0; k < NE; k++) {
            int e = ty + 16 * i, v = tx + 16 * k;
            if (e < R && v < dh) M[e * dh + v] = acc[i][k];
        }
}

// A cluster block's `[R, dh]` state tile in pieces of RT rows by 4 columns, one per
// thread: rows r0 + i, columns c0 + k. Threads past the tile hold none.
template <int RT>
struct KronTile {
    float a[RT][4];
    int r0, c0;
};

// Rows per piece for a head of up to 16·NE dims, so the pieces of one block's share
// fit in 256 threads.
template <int NE>
struct KronTileRows {
    static constexpr int value = NE <= 5 ? 2 : 4;
};

template <int RT>
__device__ __forceinline__ KronTile<RT> kron_tile(int dh) {
    KronTile<RT> q;
    int nq = (dh + 3) >> 2, id = threadIdx.x / nq;
    q.r0 = id * RT;
    q.c0 = (threadIdx.x - id * nq) * 4;
    return q;
}

template <int RT>
__device__ __forceinline__ void kron_ld(float (&x)[RT], const float* p) {
    if constexpr (RT == 2) {
        float2 v = *(const float2*)p;
        x[0] = v.x;
        x[1] = v.y;
    } else {
        float4 v = *(const float4*)p;
        x[0] = v.x;
        x[1] = v.y;
        x[2] = v.z;
        x[3] = v.w;
    }
}

// `q` = diag(γ) M, γ_e = exp(glast[e]), or 0 when `keep` is false.
template <int RT>
__device__ __forceinline__ void kron_tile_decayed(KronTile<RT>& q, const float* M,
                                                  const float* glast, bool keep, int R, int dh) {
#pragma unroll
    for (int i = 0; i < RT; i++) {
        int e = q.r0 + i;
        float gl = keep && e < R ? __expf(glast[e]) : 0.0f;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int v = q.c0 + k;
            q.a[i][k] = gl != 0.0f && v < dh ? gl * M[e * dh + v] : 0.0f;
        }
    }
}

// `q += Σ_t (s1_t kx1[t, :])ᵀ w1[t, :]`, and with TWO the same for kx2, w2, s2.
// `kx` is `[L, R]`, `w` `[L, ws]`; a null scale is 1.
template <int RT, bool TWO>
__device__ __forceinline__ void kron_tile_rank(KronTile<RT>& q, const float* kx1, const float* w1,
                                               const float* s1, const float* kx2,
                                               const float* w2, const float* s2, int ws, int L,
                                               int R, int dh) {
    if (q.r0 >= R) return;
    bool vec = (dh & 3) == 0 && (ws & 3) == 0 && R % RT == 0 && kron_aligned(kx1, 4 * RT) && kron_aligned(w1, 16) &&
               (!TWO || (kron_aligned(kx2, 4 * RT) && kron_aligned(w2, 16)));
    if (vec) {
        const float* a1 = kx1 + q.r0;
        const float* b1 = w1 + q.c0;
        const float* a2 = TWO ? kx2 + q.r0 : nullptr;
        const float* b2 = TWO ? w2 + q.c0 : nullptr;
#pragma unroll 4
        for (int t = 0; t < L; t++) {
            float a[RT], w[4];
            kron_ld<RT>(a, a1 + t * R);
            kron_ld<4>(w, b1 + t * ws);
            float sc = s1 ? s1[t] : 1.0f;
#pragma unroll
            for (int i = 0; i < RT; i++)
#pragma unroll
                for (int k = 0; k < 4; k++) q.a[i][k] += a[i] * sc * w[k];
            if constexpr (TWO) {
                kron_ld<RT>(a, a2 + t * R);
                kron_ld<4>(w, b2 + t * ws);
                sc = s2 ? s2[t] : 1.0f;
#pragma unroll
                for (int i = 0; i < RT; i++)
#pragma unroll
                    for (int k = 0; k < 4; k++) q.a[i][k] += a[i] * sc * w[k];
            }
        }
        return;
    }
    for (int t = 0; t < L; t++)
#pragma unroll
        for (int pass = 0; pass < (TWO ? 2 : 1); pass++) {
            const float* kx = pass ? kx2 : kx1;
            const float* w = pass ? w2 : w1;
            const float* sp = pass ? s2 : s1;
            float sc = sp ? sp[t] : 1.0f;
#pragma unroll
            for (int i = 0; i < RT; i++) {
                int e = q.r0 + i;
                float a = e < R ? kx[t * R + e] * sc : 0.0f;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    int v = q.c0 + k;
                    if (v < dh) q.a[i][k] += a * w[t * ws + v];
                }
            }
        }
}

template <int RT>
__device__ __forceinline__ void kron_tile_store(const KronTile<RT>& q, float* M, int R, int dh) {
#pragma unroll
    for (int i = 0; i < RT; i++)
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int e = q.r0 + i, v = q.c0 + k;
            if (e < R && v < dh) M[e * dh + v] = q.a[i][k];
        }
}

// The step sums of a chunk, `out[t] = Σ_blocks part[t]` over the cluster; `part`
// is this block's. Ends with a barrier.
__device__ __forceinline__ void kron_cluster_reduce(const float* part, float* out, int L) {
    kron_cluster_sync();
    for (int t = threadIdx.x; t < L; t += blockDim.x) {
        float x = 0.0f;
        for (int r = 0; r < KRON_CLUSTER; r++) x += kron_ld_cluster(part + t, r);
        out[t] = x;
    }
    __syncthreads();
}

#if MMA_TF32
// A scan and the per-chunk kernel after it overlap as a programmatic dependent
// launch (`pdl.rs`): the scan lets its dependent start at once, raises chunk i's
// ticket in `ready` from each cluster block once the chunk's outputs are written,
// and the dependent's block for chunk i waits for KRON_CLUSTER of them. One
// dependent block waits for the whole scan before it exits, so what follows the
// pair sees everything the scan wrote. Without `ready` none of it happens.
__device__ __forceinline__ void kron_pdl_trigger() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

__device__ __forceinline__ void kron_pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Raises ticket i for the block's writes before the barrier just passed. The last
// thread does it: the state tile leaves it idle at most head widths.
__device__ __forceinline__ void kron_signal(unsigned* ready, int i) {
    if (ready && threadIdx.x == blockDim.x - 1) {
        __threadfence();
        atomicAdd(ready + i, 1u);
    }
}

// Waits until ticket i reaches n. Ends with a barrier.
__device__ __forceinline__ void kron_await(const unsigned* ready, int i, unsigned n) {
    if (ready && threadIdx.x == 0)
        for (;;) {
            unsigned v;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready + i) : "memory");
            if (v >= n) break;
            __nanosleep(256);
        }
    __syncthreads();
}
#endif

// Segment indices from per-row reset flags already in shared `fl`, as
// `kron_segments`. Ends with a barrier.
__device__ __forceinline__ void kron_segments_sh(const int* fl, int L, int* seg) {
    if (threadIdx.x < 32) {
        int l = threadIdx.x;
        unsigned m0 = __ballot_sync(0xffffffffu, l < L && fl[l]);
        unsigned m1 = __ballot_sync(0xffffffffu, l + 32 < L && fl[l + 32]);
        unsigned le = 0xffffffffu >> (31 - l);
        if (l < L) seg[l] = __popc(m0 & le);
        if (l + 32 < L) seg[l + 32] = __popc(m0) + __popc(m1 & le);
    }
    __syncthreads();
}

// The state across chunks, one block per (b, h): each chunk's u and p into `u`, `p`
// `[B·H, T]`, the state entering each chunk but the first into
// `states [B·H, chunks - 1, dh, dh]` (nullable when there is one chunk). `s0` and
// `s_final` are nullable `[B·H, dh, dh]`.
template <int NE>
__device__ void kron_scan_fwd_t(const float* __restrict__ pk, const float* __restrict__ g,
                                const float* __restrict__ bc, const float* __restrict__ tinv,
                                const float* s0, float* states, float* s_final,
                                float* __restrict__ u, float* __restrict__ p, int B, int T, int H,
                                int dh, int C) {
    extern __shared__ float sm[];
    int bh = blockIdx.x, b = bh / H, h = bh - b * H, BH = B * H, d = H * dh;
    int nc = (T + C - 1) / C, Lc = min(C, T), tid = threadIdx.x;
    long long sz = (long long)dh * dh;
    int* seg = (int*)sm;
    float* S = sm + 64;         // [dh, dh]
    float* kx = S + sz;         // [Lc, dh]
    float* sr = kx + Lc * dh;   // [Lc]
    float* su = sr + Lc;        // [Lc]

    for (int el = tid; el < sz; el += blockDim.x) S[el] = s0 ? s0[bh * sz + el] : 0.0f;
    for (int c = 0; c < nc; c++) {
        int t0 = c * C, L = min(C, T - t0), last = L - 1;
        long long n0 = (long long)b * T + t0;
        if (c > 0 && states)
            for (int el = tid; el < sz; el += blockDim.x)
                states[((long long)bh * (nc - 1) + c - 1) * sz + el] = S[el];
        const float* K = pk + kron_pk(1, BH, bh, T, t0, dh);
        const float* V = pk + kron_pk(2, BH, bh, T, t0, dh);
        const float* G = pk + kron_pk(3, BH, bh, T, t0, dh);
        const float* ti = tinv + ((long long)bh * nc + c) * Lc * Lc;
        kron_segments(g, n0, d, L, seg);

        // p_t = (γ_t ⊙ k_t)ᵀ S0 v_t
        for (int i = tid; i < L * dh; i += blockDim.x) {
            int t = i / dh;
            kx[i] = seg[t] == 0 ? __expf(G[i]) * K[i] : 0.0f;
        }
        __syncthreads();
        kron_rows_bilinear<NE>(kx, S, V, dh, L, dh, dh, sr);
        if (tid < L) {
            long long n = n0 + tid;
            float pv = sr[tid];
            p[(long long)bh * T + t0 + tid] = pv;
            sr[tid] = kron_sigmoid(bc[n * 2 * H + H + h]) - kron_sigmoid(bc[n * 2 * H + h]) * pv;
        }
        __syncthreads();
        {
            int t = tid >> 2, part = tid & 3;
            float x = 0.0f;
            if (t < L)
                for (int j = part; j <= t; j += 4) x += ti[t * Lc + j] * sr[j];
            x = kron_quad_sum(x);
            if (part == 0 && t < L) {
                su[t] = x;
                u[(long long)bh * T + t0 + t] = x;
            }
        }
        __syncthreads();

        // S <- diag(γ_L) S + Σ_t (γ_L/γ_t ⊙ k_t)(u_t v_t)ᵀ
        for (int i = tid; i < L * dh; i += blockDim.x) {
            int t = i / dh, e = i - t * dh;
            kx[i] = seg[t] == seg[last] ? __expf(G[last * dh + e] - G[i]) * K[i] * su[t] : 0.0f;
        }
        __syncthreads();
        float acc[NE][NE];
        kron_decayed<NE, NE>(acc, S, G + last * dh, seg[last] == 0, dh, dh);
        kron_rank_update<NE, NE>(acc, kx, V, dh, L, dh, dh);
        kron_store_tile<NE, NE>(acc, S, dh, dh);
        __syncthreads();
    }
    if (s_final)
        for (int el = tid; el < sz; el += blockDim.x) s_final[bh * sz + el] = S[el];
}

// The single-block scan, by ceil(dh / 16).
extern "C" __global__ void kron_scan_fwd(const float* __restrict__ pk,
                                         const float* __restrict__ epk,
                                         const float* __restrict__ g,
                                         const float* __restrict__ bc,
                                         const float* __restrict__ tinv, const float* s0,
                                         float* states, float* s_final, float* __restrict__ u,
                                         float* __restrict__ p, int B, int T, int H, int dh,
                                         int C) {
#define KRON_SCAN_FWD(n) \
    case n: kron_scan_fwd_t<n>(pk, g, bc, tinv, s0, states, s_final, u, p, B, T, H, dh, C); break;
    switch ((dh + 15) / 16) {
        KRON_SCAN_FWD(1) KRON_SCAN_FWD(2) KRON_SCAN_FWD(3) KRON_SCAN_FWD(4)
        KRON_SCAN_FWD(5) KRON_SCAN_FWD(6) KRON_SCAN_FWD(7) KRON_SCAN_FWD(8)
    }
#undef KRON_SCAN_FWD
}

// What a cluster scan block reads of one chunk, loaded into registers a chunk ahead
// and stored to shared memory once the current chunk is done: the chunk's v rows
// (and dout rows, backward), its inverse, the owned key rows of the decayed planes
// of `kron_pack` (E1 γ ⊙ k, E2 γ_L/γ ⊙ k, and backward E3 γ ⊙ q) and of the chunk's
// last G row, the reset flags, the gate logits (and dul).
template <int NE, bool BWD>
struct KronAhead {
    float v[4 * NE], dd[BWD ? 4 * NE : 1], ts[16], e1[4 * KRON_CL_NR], e2[4 * KRON_CL_NR],
        e3[BWD ? 4 * KRON_CL_NR : 1];
    float bb, bcv, du, gl, fl;
};

// Shared copies of one chunk's `KronAhead`.
struct KronStage {
    float *Vs, *Ds, *Ts, *E1, *E2, *E3, *gl, *bb, *bcv, *du;
    int* fl;
};

template <int NE, bool BWD>
__device__ __forceinline__ void kron_ahead_load(KronAhead<NE, BWD>& a, const float* __restrict__ pk,
                                                const float* __restrict__ epk,
                                                const float* __restrict__ g,
                                                const float* __restrict__ bc,
                                                const float* __restrict__ tinv,
                                                const float* __restrict__ dytil,
                                                const float* __restrict__ dul, int bh, int b,
                                                int h, int c, int B, int T, int H, int dh, int C,
                                                int e0, int R) {
    static_assert(4 * KRON_CL_NR == 8, "the key planes load 8 per thread");
    int tid = threadIdx.x, BH = B * H, d = H * dh, nc = (T + C - 1) / C, Lc = min(C, T);
    int t0 = c * C, L = min(C, T - t0), lane = tid & 31, warp = tid >> 5;
    long long n0 = (long long)b * T + t0;
    float rdh = 1.0f / dh;
    const float* V = pk + kron_pk(2, BH, bh, T, t0, dh);
    const float* G = pk + kron_pk(3, BH, bh, T, t0, dh);
    const float* E1 = epk + kron_pk(0, BH, bh, T, t0, dh);
    const float* E2 = epk + kron_pk(1, BH, bh, T, t0, dh);
    const float* E3 = epk + kron_pk(2, BH, bh, T, t0, dh);
    const float* ti = tinv + ((long long)bh * nc + c) * Lc * Lc;
    // Every load is unconditional, from an address clamped into the chunk: what lies
    // past it is never stored, and no select waits on a load before the next chunk.
    int nv = L * dh - 1, nt = L * Lc - 1, rm = max(R - 1, 0);
#pragma unroll
    for (int k = 0; k < 4 * NE; k++) {
        int i = min(tid + 256 * k, nv);
        a.v[k] = V[i];
        if constexpr (BWD) {
            int t = kron_div(i, rdh);
            a.dd[k] = dytil[(n0 + t) * d + h * dh + i - t * dh];
        }
    }
#pragma unroll
    for (int k = 0; k < 16; k++) a.ts[k] = ti[min(tid + 256 * k, nt)];
    // Rows: dim lane, step warp + 8k. The bilinear's plane (`[dh, L]` in `epk`): step
    // lane + 32 (k % 2), dim warp + 8 (k / 2).
#pragma unroll
    for (int k = 0; k < 8; k++) {
        int er = min(lane, rm), tr = min(warp + 8 * k, L - 1);
        int ec = min(warp + 8 * (k >> 1), rm), tc = min(lane + 32 * (k & 1), L - 1);
        int ar = tr * dh + e0 + er, ac = (e0 + ec) * L + tc;
        a.e1[k] = BWD ? E1[ar] : E1[ac];
        a.e2[k] = BWD ? E2[ac] : E2[ar];
        if constexpr (BWD) a.e3[k] = E3[ar];
    }
    int tg = min(tid, rm), tl = min(tid, L - 1);
    long long n = n0 + tl;
    a.gl = G[(L - 1) * dh + e0 + tg];
    a.fl = g[n * d];
    a.bb = bc[n * 2 * H + h];
    a.bcv = BWD ? 0.0f : bc[n * 2 * H + H + h];
    a.du = BWD ? dul[(long long)bh * T + t0 + tl] : 0.0f;
}

// Stores a chunk's `KronAhead` and its segment indices: v and dout rows `kron_vs`
// apart, the bilinear's plane (E1 forward, E2 backward) `[R, Lc]`, the others
// `[L, R]`. Ends with a barrier.
template <int NE, bool BWD>
__device__ __forceinline__ void kron_ahead_store(const KronAhead<NE, BWD>& a, const KronStage& st,
                                                 int* seg, int L, int Lc, int dh, int R) {
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, vs = kron_vs(dh);
    float rdh = 1.0f / dh;
#pragma unroll
    for (int k = 0; k < 4 * NE; k++) {
        int i = tid + 256 * k;
        if (i < L * dh) {
            int t = kron_div(i, rdh), at = t * vs + i - t * dh;
            st.Vs[at] = a.v[k];
            if constexpr (BWD) st.Ds[at] = a.dd[k];
        }
    }
#pragma unroll
    for (int k = 0; k < 16; k++) {
        int i = tid + 256 * k;
        if (i < L * Lc) st.Ts[i] = a.ts[k];
    }
#pragma unroll
    for (int k = 0; k < 8; k++) {
        int er = lane, tr = warp + 8 * k, ec = warp + 8 * (k >> 1), tc = lane + 32 * (k & 1);
        bool okr = er < R && tr < L, okc = ec < R && tc < L;
        float* rp = BWD ? st.E1 : st.E2;
        float* cp = BWD ? st.E2 : st.E1;
        if (okr) rp[tr * R + er] = BWD ? a.e1[k] : a.e2[k];
        if (okc) cp[ec * Lc + tc] = BWD ? a.e2[k] : a.e1[k];
        if constexpr (BWD)
            if (okr) st.E3[tr * R + er] = a.e3[k];
    }
    if (tid < R) st.gl[tid] = a.gl;
    if (tid < L) {
        st.fl[tid] = a.fl <= KRON_RESET;
        st.bb[tid] = a.bb;
        st.bcv[tid] = a.bcv;
        st.du[tid] = a.du;
    }
    __syncthreads();
    kron_segments_sh(st.fl, L, seg);
}

// Carves a cluster scan's shared memory after the 64 segment slots: the owned
// state rows, two step vectors, the exchange buffers, then
// the staged chunk (`scan_launch` in kron.rs sizes it).
__device__ __forceinline__ KronStage kron_cluster_smem(float* sm, int RB, int dh, int Lc, bool bwd,
                                                       float** M, float** s1, float** s2,
                                                       float** part) {
    KronStage st;
    int vs = kron_vs(dh);
    *M = sm + 64;
    *s1 = *M + RB * dh;
    *s2 = *s1 + Lc;
    *part = *s2 + Lc;
    st.Vs = *part + 2 * Lc;
    st.Ds = st.Vs + Lc * vs;
    st.Ts = st.Ds + (bwd ? Lc * vs : 0);
    st.E1 = st.Ts + Lc * Lc;
    st.E2 = st.E1 + Lc * RB;
    st.E3 = st.E2 + Lc * RB;
    st.gl = st.E3 + (bwd ? Lc * RB : 0);
    st.bb = st.gl + RB;
    st.bcv = st.bb + Lc;
    st.du = st.bcv + Lc;
    st.fl = (int*)(st.du + Lc);
    return st;
}

#if MMA_TF32 && __CUDA_ARCH__ >= 900
// `kron_scan_fwd` over a cluster of KRON_CLUSTER blocks per (b, h), each owning at
// most 128 / KRON_CLUSTER rows of the state. Grid (B·H·KRON_CLUSTER).
template <int NE>
__device__ void kron_scan_fwd_cl_t(const float* __restrict__ pk, const float* __restrict__ epk,
                                   const float* __restrict__ g,
                                   const float* __restrict__ bc, const float* __restrict__ tinv,
                                   const float* s0, float* states, float* s_final,
                                   float* __restrict__ u, float* __restrict__ p,
                                   unsigned* ready, int B, int T, int H, int dh, int C) {
    extern __shared__ float sm[];
    kron_pdl_trigger();
    int rank = kron_cluster_rank();
    int bh = blockIdx.x / KRON_CLUSTER, b = bh / H, h = bh - b * H;
    int nc = (T + C - 1) / C, Lc = min(C, T), tid = threadIdx.x;
    int RB = (dh + KRON_CLUSTER - 1) / KRON_CLUSTER, e0 = min(rank * RB, dh), R = min(RB, dh - e0);
    long long sz = (long long)dh * dh, own = (long long)e0 * dh;
    int rn = R * dh;
    int* seg = (int*)sm;
    float *S, *sr, *su, *part0;
    KronStage st = kron_cluster_smem(sm, RB, dh, Lc, false, &S, &sr, &su, &part0);
    KronAhead<NE, false> ah;

    for (int el = tid; el < rn; el += blockDim.x) S[el] = s0 ? s0[bh * sz + own + el] : 0.0f;
    kron_ahead_load<NE, false>(ah, pk, epk, g, bc, tinv, nullptr, nullptr, bh, b, h, 0, B, T, H,
                               dh, C, e0, R);
    kron_ahead_store<NE, false>(ah, st, seg, min(C, T), Lc, dh, R);
    for (int c = 0; c < nc; c++) {
        int t0 = c * C, L = min(C, T - t0), last = L - 1;
        if (c > 0 && states)
            for (int el = tid; el < rn; el += blockDim.x)
                states[((long long)bh * (nc - 1) + c - 1) * sz + own + el] = S[el];
        if (c + 1 < nc)
            kron_ahead_load<NE, false>(ah, pk, epk, g, bc, tinv, nullptr, nullptr, bh, b, h, c + 1,
                                       B, T, H, dh, C, e0, R);

        // p_t = (γ_t ⊙ k_t)ᵀ S0 v_t
        float* part = part0 + (c & 1) * Lc;
        kron_bilinear<NE>(st.E1, S, st.Vs, kron_vs(dh), L, Lc, R, dh, part);
        kron_cluster_reduce(part, sr, L);
        if (tid < L) {
            float pv = sr[tid];
            if (rank == 0) p[(long long)bh * T + t0 + tid] = pv;
            sr[tid] = kron_sigmoid(st.bcv[tid]) - kron_sigmoid(st.bb[tid]) * pv;
        }
        __syncthreads();
        {
            int t = tid >> 2, q4 = tid & 3;
            float x = 0.0f;
            if (t < L)
                for (int j = q4; j <= t; j += 4) x += st.Ts[t * Lc + j] * sr[j];
            x = kron_quad_sum(x);
            if (q4 == 0 && t < L) {
                su[t] = x;
                if (rank == 0) u[(long long)bh * T + t0 + t] = x;
            }
        }
        __syncthreads();
        kron_signal(ready, bh * nc + c);

        // S <- diag(γ_L) S + Σ_t (γ_L/γ_t ⊙ k_t)(u_t v_t)ᵀ
        constexpr int RT = KronTileRows<NE>::value;
        KronTile<RT> q = kron_tile<RT>(dh);
        kron_tile_decayed<RT>(q, S, st.gl, seg[last] == 0, R, dh);
        kron_tile_rank<RT, false>(q, st.E2, st.Vs, su, nullptr, nullptr, nullptr, kron_vs(dh), L,
                                  R, dh);
        kron_tile_store<RT>(q, S, R, dh);
        __syncthreads();
        if (c + 1 < nc) kron_ahead_store<NE, false>(ah, st, seg, min(C, T - t0 - C), Lc, dh, R);
    }
    if (s_final)
        for (int el = tid; el < rn; el += blockDim.x) s_final[bh * sz + own + el] = S[el];
    kron_cluster_sync();
}

extern "C" __global__ void __cluster_dims__(KRON_CLUSTER, 1, 1) __launch_bounds__(256)
    kron_scan_fwd_cl(const float* __restrict__ pk, const float* __restrict__ epk,
                     const float* __restrict__ g,
                     const float* __restrict__ bc, const float* __restrict__ tinv,
                     const float* s0, float* states, float* s_final, float* __restrict__ u,
                     float* __restrict__ p, unsigned* ready, int B, int T, int H, int dh, int C) {
#define KRON_SCAN_FWD(n)                                                                    \
    case n:                                                                                 \
        kron_scan_fwd_cl_t<n>(pk, epk, g, bc, tinv, s0, states, s_final, u, p, ready, B, T, H, dh, C); \
        break;
    switch ((dh + 15) / 16) {
        KRON_SCAN_FWD(1) KRON_SCAN_FWD(2) KRON_SCAN_FWD(3) KRON_SCAN_FWD(4)
        KRON_SCAN_FWD(5) KRON_SCAN_FWD(6) KRON_SCAN_FWD(7) KRON_SCAN_FWD(8)
    }
#undef KRON_SCAN_FWD
}
#endif


// The state a chunk starts from: `s0` for the first, else its slot of `states`.
// Null when it is zero.
__device__ __forceinline__ const float* kron_entry(const float* s0, const float* states, int bh,
                                                   int c, int nc, long long sz) {
    if (c == 0) return s0 ? s0 + bh * sz : nullptr;
    return states + ((long long)bh * (nc - 1) + c - 1) * sz;
}

#if MMA_TF32
// The readout `ytil [rows, H·dh]` of every chunk, as one product per chunk:
// ytil = [γ ⊙ q (first segment) | Aq diag(u)] [S0 ; V], the inner index in slabs of
// 32, each loaded into registers while the one before it is multiplied, four
// columns to a load where the shapes allow. 16 x 16 threads own steps ty + 16i and
// dims tx + 16k. With `hc` also hc = σ(o) ⊙ γ ⊙ ytil / rms(ytil), o from `xh`,
// copied to shared while the products run.
template <int NE>
__device__ void kron_chunk_out_t(const float* __restrict__ pk, const float* __restrict__ g,
                                 const float* __restrict__ mats, const float* s0,
                                 const float* states, const float* u,
                                 const float* __restrict__ xh, const float* __restrict__ gamma,
                                 float* __restrict__ ytil, float* __restrict__ hc, int hbf,
                                 const unsigned* ready, int B, int T, int H, int dh, int C,
                                 float eps) {
    extern __shared__ float sm[];
    const int KT = 32, XS = KT + 4, NW = (KRON_MAX_DH / 4 * KT + 255) / 256;
    int bh = blockIdx.x, b = bh / H, h = bh - b * H, BH = B * H, d = H * dh, c = blockIdx.y;
    int nc = gridDim.y, t0 = c * C, L = min(C, T - t0), Lc = min(C, T), tid = threadIdx.x;
    int WS = (dh + 3) & ~3, q4 = WS >> 2;
    long long sz = (long long)dh * dh;
    int* seg = (int*)sm;
    float* su = sm + 64;          // [64]
    float* X = su + 64;           // [64, XS]
    float* W = X + 64 * XS;       // [KT, WS]
    float* O = W + KT * WS;       // [64, WS]: the o gate, with hc
    long long n0 = (long long)b * T + t0;
    const float* Q = pk + kron_pk(0, BH, bh, T, t0, dh);
    const float* V = pk + kron_pk(2, BH, bh, T, t0, dh);
    const float* G = pk + kron_pk(3, BH, bh, T, t0, dh);
    const float* Aq = kron_plane(mats, 0, BH, bh, c, nc, Lc);
    const float* S0 = kron_entry(s0, states, bh, c, nc, sz);
    bool vq = (dh & 3) == 0 && (Lc & 3) == 0 && kron_aligned(pk, 16) && kron_aligned(mats, 16) &&
              kron_aligned(S0, 16);
    if (hc) {
        const float* og = xh + n0 * 4 * d + 3 * d + h * dh;
        if ((dh & 3) == 0 && kron_aligned(xh, 16))
            for (int q = tid; q < 64 * q4; q += blockDim.x) {
                int t = q / q4, c4 = (q - t * q4) * 4;
                cp_async16(O + t * WS + c4, og + (long long)min(t, L - 1) * 4 * d + c4, t < L ? 16 : 0);
            }
        else
            for (int q = tid; q < 64 * dh; q += blockDim.x) {
                int t = q / dh, v = q - t * dh;
                cp_async4(O + t * WS + v, og + (long long)min(t, L - 1) * 4 * d + v, t < L ? 4 : 0);
            }
        cp_async_commit();
    }
    kron_segments(g, n0, d, L, seg);
    // The scan's u and entry states from here on.
    kron_await(ready, bh * nc + c, KRON_CLUSTER);
    if (tid < 64) su[tid] = tid < L ? u[(long long)bh * T + t0 + tid] : 0.0f;
    __syncthreads();

    // Up to four floats from p, the first n of them when vq is off.
    auto ld4 = [&](const float* p, bool ok, int n) {
        float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (!ok) return z;
        if (vq) return *(const float4*)p;
        return make_float4(p[0], n > 1 ? p[1] : 0.0f, n > 2 ? p[2] : 0.0f, n > 3 ? p[3] : 0.0f);
    };
    // Slab s covers S0's rows kb.. for s < n1, else steps kb..: X four columns at
    // (t, w) for tid and tid + 256, W four columns of row r, a slot per 256 threads.
    int n1 = S0 ? (dh + KT - 1) / KT : 0, ns = n1 + (L + KT - 1) / KT;
    float4 xa[2], xb[2], wv[NW];
    auto fetch = [&](int sl) {
        bool dims = sl < n1;
        int kb = (dims ? sl : sl - n1) * KT;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int q = tid + 256 * i, t = q >> 3, k = kb + (q & 7) * 4;
            if (dims) {
                bool ok = t < L && seg[t] == 0 && k < dh;
                xa[i] = ld4(Q + t * dh + k, ok, dh - k);
                xb[i] = ld4(G + t * dh + k, ok, dh - k);
            } else
                xa[i] = ld4(Aq + t * Lc + k, t < L && k <= t, Lc - k);
        }
#pragma unroll
        for (int i = 0; i < NW; i++) {
            int q = tid + 256 * i, r = q / q4, c4 = (q - r * q4) * 4, k = kb + r;
            bool ok = r < KT && k < (dims ? dh : L) && c4 < dh;
            wv[i] = ld4((dims ? S0 : V) + k * dh + c4, ok, dh - c4);
        }
    };
    auto stage = [&](int sl) {
        bool dims = sl < n1;
        int kb = (dims ? sl : sl - n1) * KT;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int q = tid + 256 * i, t = q >> 3, w = (q & 7) * 4, k = kb + w;
            float4 x = xa[i];
            if (dims) {
                float4 e = xb[i];
                x = make_float4(__expf(e.x) * x.x, __expf(e.y) * x.y, __expf(e.z) * x.z, __expf(e.w) * x.w);
            } else
                x = make_float4(k <= t ? x.x * su[k] : 0.0f, k + 1 <= t ? x.y * su[k + 1] : 0.0f,
                                k + 2 <= t ? x.z * su[k + 2] : 0.0f, k + 3 <= t ? x.w * su[k + 3] : 0.0f);
            *(float4*)(X + t * XS + w) = x;
        }
#pragma unroll
        for (int i = 0; i < NW; i++) {
            int q = tid + 256 * i, r = q / q4, c4 = (q - r * q4) * 4;
            if (r < KT) *(float4*)(W + r * WS + c4) = wv[i];
        }
    };

    int ty = tid >> 4, tx = tid & 15;
    float acc[KRON_MAXT][NE];
#pragma unroll
    for (int i = 0; i < KRON_MAXT; i++)
#pragma unroll
        for (int k = 0; k < NE; k++) acc[i][k] = 0.0f;
    if (ns > 0) fetch(0);
    for (int sl = 0; sl < ns; sl++) {
        stage(sl);
        __syncthreads();
        if (sl + 1 < ns) fetch(sl + 1);
        int KW = sl < n1 ? min(KT, dh - sl * KT) : min(KT, L - (sl - n1) * KT);
        for (int w = 0; w < KW; w++) {
            float x[KRON_MAXT], y[NE];
#pragma unroll
            for (int i = 0; i < KRON_MAXT; i++) x[i] = X[(ty + 16 * i) * XS + w];
#pragma unroll
            for (int k = 0; k < NE; k++) y[k] = W[w * WS + min(tx + 16 * k, dh - 1)];
#pragma unroll
            for (int i = 0; i < KRON_MAXT; i++)
#pragma unroll
                for (int k = 0; k < NE; k++) acc[i][k] += x[i] * y[k];
        }
        __syncthreads();
    }
    if (hc) {
        cp_async_wait<0>();
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < KRON_MAXT; i++) {
        int t = ty + 16 * i;
        long long n = n0 + t;
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < NE; k++) {
            int v = tx + 16 * k;
            if (v < dh) ss += acc[i][k] * acc[i][k];
            if (t < L && v < dh) ytil[n * d + h * dh + v] = acc[i][k];
        }
        if (!hc) continue;
        float r = rsqrtf(kron_row16_sum(ss) / dh + eps);
#pragma unroll
        for (int k = 0; k < NE; k++) {
            int v = tx + 16 * k;
            if (t < L && v < dh)
                kron_put(hc, n * d + h * dh + v, kron_sigmoid(O[t * WS + v]) * gamma[h * dh + v] * acc[i][k] * r, hbf);
        }
    }
    if (ready && bh == BH - 1 && c == nc - 1) kron_pdl_wait();
}

// By ceil(dh / 16). Grid (B·H, chunks).
extern "C" __global__ void kron_chunk_out(const float* __restrict__ pk, const float* __restrict__ g,
                                          const float* __restrict__ mats, const float* s0,
                                          const float* states, const float* u,
                                          const float* __restrict__ xh, const float* __restrict__ gamma,
                                          float* __restrict__ ytil, float* __restrict__ hc, int hbf,
                                          const unsigned* ready, int B, int T, int H, int dh, int C,
                                          float eps) {
#define KRON_CHUNK_OUT(n)                                                                  \
    case n: kron_chunk_out_t<n>(pk, g, mats, s0, states, u, xh, gamma, ytil, hc, hbf, ready, B, T, H, dh, C, eps); break;
    switch ((dh + 15) / 16) {
        KRON_CHUNK_OUT(1) KRON_CHUNK_OUT(2) KRON_CHUNK_OUT(3) KRON_CHUNK_OUT(4)
        KRON_CHUNK_OUT(5) KRON_CHUNK_OUT(6) KRON_CHUNK_OUT(7) KRON_CHUNK_OUT(8)
    }
#undef KRON_CHUNK_OUT
}
#endif // MMA_TF32

// The state gradient across chunks, right to left, one block per (b, h). For each
// chunk: `dr = Tinvᵀ du` into `dr [B·H, T]`, du taking the readout's share from
// `dul` (see `kron_vd_dul`), and the gradient wrt the state the chunk ends with into
// `dstates [B·H, chunks - 1, dh, dh]` (all chunks but the last, whose is `ds_in`).
// `ds_in`, `ds0` are nullable `[B·H, dh, dh]`.
template <int NE>
__device__ void kron_scan_bwd_t(const float* __restrict__ pk, const float* __restrict__ g,
                                const float* __restrict__ bc, const float* __restrict__ dul,
                                const float* __restrict__ tinv, const float* __restrict__ dytil,
                                const float* ds_in, float* ds0, float* dstates,
                                float* __restrict__ dr, int B, int T, int H, int dh, int C) {
    extern __shared__ float sm[];
    int bh = blockIdx.x, b = bh / H, h = bh - b * H, BH = B * H, d = H * dh;
    int nc = (T + C - 1) / C, Lc = min(C, T), tid = threadIdx.x;
    long long sz = (long long)dh * dh, ll = (long long)Lc * Lc;
    int* seg = (int*)sm;
    float* dS = sm + 64;        // [dh, dh]
    float* kx = dS + sz;        // [Lc, dh]
    float* sdu = kx + Lc * dh;  // [Lc]
    float* sdp = sdu + Lc;      // [Lc]

    for (int el = tid; el < sz; el += blockDim.x) dS[el] = ds_in ? ds_in[bh * sz + el] : 0.0f;
    for (int c = nc - 1; c >= 0; c--) {
        int t0 = c * C, L = min(C, T - t0), last = L - 1;
        long long n0 = (long long)b * T + t0;
        if (c < nc - 1)
            for (int el = tid; el < sz; el += blockDim.x)
                dstates[((long long)bh * (nc - 1) + c) * sz + el] = dS[el];
        const float* Q = pk + kron_pk(0, BH, bh, T, t0, dh);
        const float* K = pk + kron_pk(1, BH, bh, T, t0, dh);
        const float* V = pk + kron_pk(2, BH, bh, T, t0, dh);
        const float* G = pk + kron_pk(3, BH, bh, T, t0, dh);
        const float* ti = tinv + ((long long)bh * nc + c) * ll;
        kron_segments(g, n0, d, L, seg);

        // du_t = dul_t + (γ_L/γ_t ⊙ k_t)ᵀ dS v_t
        for (int i = tid; i < L * dh; i += blockDim.x) {
            int t = i / dh, e = i - t * dh;
            kx[i] = seg[t] == seg[last] ? __expf(G[last * dh + e] - G[i]) * K[i] : 0.0f;
        }
        __syncthreads();
        kron_rows_bilinear<NE>(kx, dS, V, dh, L, dh, dh, sdu);
        if (tid < L) sdu[tid] += dul[(long long)bh * T + t0 + tid];
        __syncthreads();
        {
            int t = tid >> 2, q4 = tid & 3;
            float x = 0.0f;
            if (t < L)
                for (int s = t + q4; s < L; s += 4) x += ti[s * Lc + t] * sdu[s];
            x = kron_quad_sum(x);
            if (q4 == 0 && t < L) {
                dr[(long long)bh * T + t0 + t] = x;
                sdp[t] = -kron_sigmoid(bc[(n0 + t) * 2 * H + h]) * x;
            }
        }
        if (c == 0 && !ds0) break;

        // dS0 = diag(γ_L) dS + Σ_t γ_t ⊙ (q_t dout_tᵀ + dp_t k_t v_tᵀ)
        for (int i = tid; i < L * dh; i += blockDim.x) {
            int r = i / dh;
            kx[i] = seg[r] == 0 ? __expf(G[i]) * Q[i] : 0.0f;
        }
        __syncthreads();
        float acc[NE][NE];
        kron_decayed<NE, NE>(acc, dS, G + last * dh, seg[last] == 0, dh, dh);
        kron_rank_update<NE, NE>(acc, kx, dytil + n0 * d + h * dh, d, L, dh, dh);
        __syncthreads();
        for (int i = tid; i < L * dh; i += blockDim.x) {
            int r = i / dh;
            kx[i] = seg[r] == 0 ? __expf(G[i]) * K[i] * sdp[r] : 0.0f;
        }
        __syncthreads();
        kron_rank_update<NE, NE>(acc, kx, V, dh, L, dh, dh);
        kron_store_tile<NE, NE>(acc, dS, dh, dh);
        __syncthreads();
    }
    if (ds0)
        for (int el = tid; el < sz; el += blockDim.x) ds0[bh * sz + el] = dS[el];
}

// The single-block scan, by ceil(dh / 16).
extern "C" __global__ void kron_scan_bwd(const float* __restrict__ pk,
                                         const float* __restrict__ epk,
                                         const float* __restrict__ g,
                                         const float* __restrict__ bc,
                                         const float* __restrict__ dul,
                                         const float* __restrict__ tinv,
                                         const float* __restrict__ dytil, const float* ds_in,
                                         float* ds0, float* dstates, float* __restrict__ dr,
                                         int B, int T, int H, int dh, int C) {
#define KRON_SCAN_BWD(n)                                                                      \
    case n:                                                                                   \
        kron_scan_bwd_t<n>(pk, g, bc, dul, tinv, dytil, ds_in, ds0, dstates, dr, B, T, H, dh, \
                           C);                                                                \
        break;
    switch ((dh + 15) / 16) {
        KRON_SCAN_BWD(1) KRON_SCAN_BWD(2) KRON_SCAN_BWD(3) KRON_SCAN_BWD(4)
        KRON_SCAN_BWD(5) KRON_SCAN_BWD(6) KRON_SCAN_BWD(7) KRON_SCAN_BWD(8)
    }
#undef KRON_SCAN_BWD
}

#if MMA_TF32 && __CUDA_ARCH__ >= 900
// `kron_scan_bwd` over a cluster of KRON_CLUSTER blocks per (b, h), each owning at
// most 128 / KRON_CLUSTER rows of the state gradient. Grid (B·H·KRON_CLUSTER).
template <int NE>
__device__ void kron_scan_bwd_cl_t(const float* __restrict__ pk, const float* __restrict__ epk,
                                   const float* __restrict__ g,
                                   const float* __restrict__ bc, const float* __restrict__ dul,
                                   const float* __restrict__ tinv,
                                   const float* __restrict__ dytil, const float* ds_in,
                                   float* ds0, float* dstates, float* __restrict__ dr,
                                   unsigned* ready, int B, int T, int H, int dh, int C) {
    extern __shared__ float sm[];
    kron_pdl_trigger();
    int rank = kron_cluster_rank();
    int bh = blockIdx.x / KRON_CLUSTER, b = bh / H, h = bh - b * H;
    int nc = (T + C - 1) / C, Lc = min(C, T), tid = threadIdx.x;
    int RB = (dh + KRON_CLUSTER - 1) / KRON_CLUSTER, e0 = min(rank * RB, dh), R = min(RB, dh - e0);
    long long sz = (long long)dh * dh, own = (long long)e0 * dh;
    int rn = R * dh;
    int* seg = (int*)sm;
    float *dS, *sdu, *sdp, *part0;
    KronStage st = kron_cluster_smem(sm, RB, dh, Lc, true, &dS, &sdu, &sdp, &part0);
    KronAhead<NE, true> ah;

    for (int el = tid; el < rn; el += blockDim.x)
        dS[el] = ds_in ? ds_in[bh * sz + own + el] : 0.0f;
    kron_ahead_load<NE, true>(ah, pk, epk, g, bc, tinv, dytil, dul, bh, b, h, nc - 1, B, T, H, dh,
                              C, e0, R);
    kron_ahead_store<NE, true>(ah, st, seg, T - (nc - 1) * C, Lc, dh, R);
    for (int c = nc - 1; c >= 0; c--) {
        int t0 = c * C, L = min(C, T - t0), last = L - 1;
        if (c < nc - 1)
            for (int el = tid; el < rn; el += blockDim.x)
                dstates[((long long)bh * (nc - 1) + c) * sz + own + el] = dS[el];
        if (c > 0)
            kron_ahead_load<NE, true>(ah, pk, epk, g, bc, tinv, dytil, dul, bh, b, h, c - 1, B, T,
                                      H, dh, C, e0, R);

        // du_t = dul_t + (γ_L/γ_t ⊙ k_t)ᵀ dS v_t
        float* part = part0 + (c & 1) * Lc;
        kron_bilinear<NE>(st.E2, dS, st.Vs, kron_vs(dh), L, Lc, R, dh, part);
        kron_cluster_reduce(part, sdu, L);
        {
            int t = tid >> 2, q4 = tid & 3;
            float x = 0.0f;
            if (t < L)
                for (int s = t + q4; s < L; s += 4) x += st.Ts[s * Lc + t] * (sdu[s] + st.du[s]);
            x = kron_quad_sum(x);
            if (q4 == 0 && t < L) {
                if (rank == 0) dr[(long long)bh * T + t0 + t] = x;
                sdp[t] = -kron_sigmoid(st.bb[t]) * x;
            }
        }
        __syncthreads();
        kron_signal(ready, bh * nc + c);
        if (c == 0 && !ds0) break;

        // dS0 = diag(γ_L) dS + Σ_t γ_t ⊙ (q_t dout_tᵀ + dp_t k_t v_tᵀ)
        constexpr int RT = KronTileRows<NE>::value;
        KronTile<RT> q = kron_tile<RT>(dh);
        kron_tile_decayed<RT>(q, dS, st.gl, seg[last] == 0, R, dh);
        kron_tile_rank<RT, true>(q, st.E3, st.Ds, nullptr, st.E1, st.Vs, sdp, kron_vs(dh), L, R,
                                 dh);
        kron_tile_store<RT>(q, dS, R, dh);
        __syncthreads();
        if (c > 0) kron_ahead_store<NE, true>(ah, st, seg, C, Lc, dh, R);
    }
    if (ds0)
        for (int el = tid; el < rn; el += blockDim.x) ds0[bh * sz + own + el] = dS[el];
    kron_cluster_sync();
}

extern "C" __global__ void __cluster_dims__(KRON_CLUSTER, 1, 1) __launch_bounds__(256)
    kron_scan_bwd_cl(const float* __restrict__ pk, const float* __restrict__ epk,
                     const float* __restrict__ g,
                     const float* __restrict__ bc, const float* __restrict__ dul,
                     const float* __restrict__ tinv, const float* __restrict__ dytil,
                     const float* ds_in, float* ds0, float* dstates, float* __restrict__ dr,
                     unsigned* ready, int B, int T, int H, int dh, int C) {
#define KRON_SCAN_BWD(n)                                                                        \
    case n:                                                                                     \
        kron_scan_bwd_cl_t<n>(pk, epk, g, bc, dul, tinv, dytil, ds_in, ds0, dstates, dr, ready, B, T, \
                              H, dh, C);                                                        \
        break;
    switch ((dh + 15) / 16) {
        KRON_SCAN_BWD(1) KRON_SCAN_BWD(2) KRON_SCAN_BWD(3) KRON_SCAN_BWD(4)
        KRON_SCAN_BWD(5) KRON_SCAN_BWD(6) KRON_SCAN_BWD(7) KRON_SCAN_BWD(8)
    }
#undef KRON_SCAN_BWD
}
#endif

// Dims to a block of `kron_bwd_post`, and its threads, one per (step, dim).
#define KRON_SLAB 16
#define KRON_POST_THREADS 256

__device__ __forceinline__ int kron_tri(int t, int j) { return t * (t + 1) / 2 + j; }

// Tensor-core kernels: only in the module built with MMA_TF32.
#if MMA_TF32
__device__ __forceinline__ unsigned kron_tf32(float x) {
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

// A tf32 operand, split by `kron_mma` itself: the 3xtf32 products take its leading
// 19 bits (what the tensor cores read of an f32) and the f32 rest as the two halves,
// two instructions an element; the plain ones its rounding.
struct KronTf {
    float x;
};

__device__ __forceinline__ KronTf kron_split(float x) { return {x}; }

__device__ __forceinline__ unsigned kron_head(float x) { return __float_as_uint(x) & 0xffffe000u; }

__device__ __forceinline__ unsigned kron_tail(float x) {
    return __float_as_uint(x - __uint_as_float(kron_head(x)));
}

__device__ __forceinline__ void kron_mma1(float* d, unsigned a0, unsigned a1, unsigned a2,
                                          unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// d += a·b on a 16x8 tile, contracting 8: a [16, 8] row-major, b [8, 8]. With X3
// the cross terms of the splits go first, else only the roundings multiply.
template <bool X3>
__device__ __forceinline__ void kron_mma(float* d, const KronTf* a, const KronTf* b) {
    if (X3) {
        unsigned ah[4], bh[2];
#pragma unroll
        for (int i = 0; i < 4; i++) ah[i] = kron_head(a[i].x);
        bh[0] = kron_head(b[0].x), bh[1] = kron_head(b[1].x);
        kron_mma1(d, kron_tail(a[0].x), kron_tail(a[1].x), kron_tail(a[2].x), kron_tail(a[3].x), bh[0], bh[1]);
        kron_mma1(d, ah[0], ah[1], ah[2], ah[3], kron_tail(b[0].x), kron_tail(b[1].x));
        kron_mma1(d, ah[0], ah[1], ah[2], ah[3], bh[0], bh[1]);
    } else {
        kron_mma1(d, kron_tf32(a[0].x), kron_tf32(a[1].x), kron_tf32(a[2].x), kron_tf32(a[3].x),
                  kron_tf32(b[0].x), kron_tf32(b[1].x));
    }
}

// The four A-fragment entries of a lane at rows r0, r1 = r0 + 8 and columns j0,
// j1 = j0 + 4, gathered by `at(row, col)`.
template <class F>
__device__ __forceinline__ void kron_frag_a(KronTf* a, int r0, int j0, F at) {
    a[0] = kron_split(at(r0, j0));
    a[1] = kron_split(at(r0 + 8, j0));
    a[2] = kron_split(at(r0, j0 + 4));
    a[3] = kron_split(at(r0 + 8, j0 + 4));
}

// `kron_pack` with the forward's pair matrices into the planes of
// `mats [3, B·H, chunks, Lc, Lc]` (only Aq's without `full`, all the recurrence
// itself reads):
// Aq_tj = Σ_e q_te k_je γ_te/γ_je (j <= t), Ak_tj, the same with k_t (j < t), both 0
// across a segment border, and Vv_tj = v_t · v_j (j < t); and from them
// (I + diag(β) strict(Ak ⊙ Vv))⁻¹ into `tinv [B·H, chunks, Lc, Lc]`. Grid
// (B·H, chunks). The chunk's G is summed in shared memory first, and the packed rows
// are written as they are staged, 8 dims at a time, so nothing is read back. Steps go
// in blocks of 16. For j in an earlier block than t the decay splits at r, the first
// step of t's block, as exp(G_t - G_j) = exp(G_t - G_r) exp(G_r - G_j), both factors
// at most 1 since G does not rise within a chunk, so those blocks and all of Vv are
// 3xtf32 matrix products: warps 0-5 own one block pair (I, J) below the diagonal for
// Aq, Ak and Vv, warps 6 and 7 two diagonal blocks of Vv. The diagonal blocks of Aq
// and Ak take an exp per pair, a 2 x 2 tile per thread. The inverse inverts the
// diagonal blocks one warp each, then fills the blocks below them one diagonal at a
// time.
template <bool SILU>
__device__ __forceinline__ void kron_pack_mats_t(
    const float* __restrict__ xh, const float* __restrict__ invn, const float* __restrict__ g,
    const float* __restrict__ bc, float* __restrict__ pk, float* __restrict__ epk, int bwd,
    int full, float* __restrict__ mats, float* __restrict__ tinv, int B, int T, int H, int dh, int C) {
    const int ES = 8, XS = 12, RS = ES + 1, W = 65, PER = 64 * ES / 256;
    // [64, XS] planes Pq = q e^{G-G_r}, Pk = k e^{G-G_r} and Pv = v; Pb [96, XS] holds
    // k_j e^{G_{16I}-G_j} for j < 16I, block I at row 16 I (I - 1) / 2; Rd [64, RS]
    // holds (q, k, G) per step; then the chunk's G, [64, dh].
    extern __shared__ __align__(16) float sm[];
    __shared__ int seg[64];
    __shared__ float beta[64];
    int bh = blockIdx.x, b = bh / H, h = bh - b * H, BH = B * H, d = H * dh, c = blockIdx.y;
    int nc = gridDim.y, t0 = c * C, L = min(C, T - t0), Lc = min(C, T), tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, last = L - 1;
    float* Pq = sm;
    float* Pk = Pq + 64 * XS;
    float* Pv = Pk + 64 * XS;
    float* Pb = Pv + 64 * XS;
    float4* Rd = (float4*)(Pb + 96 * XS);
    float* Gf = (float*)(Rd + 64 * RS);
    long long n0 = (long long)b * T + t0;
    float* Q = pk + kron_pk(0, BH, bh, T, t0, dh);
    float* K = pk + kron_pk(1, BH, bh, T, t0, dh);
    float* V = pk + kron_pk(2, BH, bh, T, t0, dh);
    float* G = pk + kron_pk(3, BH, bh, T, t0, dh);
    // The raw q, k, v of a slab, one ahead and unscaled so the loads stay in flight
    // (activated where they are used), and the norms of the thread's rows.
    float fq[PER], fk[PER], fv[PER], nq[PER], nk[PER], nv[PER];
#pragma unroll
    for (int it = 0; it < PER; it++) {
        int r = (tid + it * 256) / ES;
        const float* nr = invn + (n0 + r) * 3 * H;
        nq[it] = r < L ? nr[h] : 0.0f;
        nk[it] = r < L ? nr[H + h] : 0.0f;
        nv[it] = r < L ? nr[2 * H + h] : 0.0f;
    }
    auto fetch = [&](int e0) {
#pragma unroll
        for (int it = 0; it < PER; it++) {
            int i = tid + it * 256, r = i / ES, e = e0 + i - r * ES;
            bool ok = r < L && e < dh;
            const float* row = xh + (n0 + r) * 4 * d + h * dh + e;
            fq[it] = ok ? row[0] : 0.0f;
            fk[it] = ok ? row[d] : 0.0f;
            fv[it] = ok ? row[2 * d] : 0.0f;
        }
    };
    fetch(0);
    float bl = tid < L ? bc[(n0 + tid) * 2 * H + h] : 0.0f;
    // The chunk's g into Gf, each row's reset flag into seg, then seg made the
    // segment indices.
    if ((dh & 3) == 0 && kron_aligned(g, 16)) {
        int q4 = dh >> 2;
#pragma unroll
        for (int it = 0; it < 64 * KRON_MAX_DH / 4 / 256; it++) {
            int i = tid + it * 256, t = i / q4, e = (i - t * q4) * 4;
            if (t >= 64) continue;
            float4 gv = t < L ? *(const float4*)(g + (n0 + t) * d + h * dh + e)
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (e == 0) seg[t] = gv.x <= KRON_RESET;
            gv.x = gv.x > KRON_RESET ? gv.x : 0.0f;
            gv.y = gv.y > KRON_RESET ? gv.y : 0.0f;
            gv.z = gv.z > KRON_RESET ? gv.z : 0.0f;
            gv.w = gv.w > KRON_RESET ? gv.w : 0.0f;
            *(float4*)(Gf + t * dh + e) = gv;
        }
    } else {
        for (int i = tid; i < 64 * dh; i += blockDim.x) {
            int t = i / dh, e = i - t * dh;
            float gv = t < L ? g[(n0 + t) * d + h * dh + e] : 0.0f;
            if (e == 0) seg[t] = gv <= KRON_RESET;
            Gf[i] = gv > KRON_RESET ? gv : 0.0f;
        }
    }
    if (tid < 64) beta[tid] = tid < L ? kron_sigmoid(bl) : 0.0f;
    __syncthreads();
    if (tid < 32) {
        int l = tid;
        unsigned m0 = __ballot_sync(0xffffffffu, l < L && seg[l]);
        unsigned m1 = __ballot_sync(0xffffffffu, l + 32 < L && seg[l + 32]);
        unsigned le = 0xffffffffu >> (31 - l);
        seg[l] = __popc(m0 & le);
        seg[l + 32] = __popc(m0) + __popc(m1 & le);
    }
    for (int e = tid; e < dh; e += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < L; t++) Gf[t * dh + e] = acc += Gf[t * dh + e];
    }
    __syncthreads();
    // Warps 0-5: the block pair (I, J), warp = I (I - 1) / 2 + J; warps 6, 7: diagonal
    // blocks 2 (warp - 6) and one past it. Fragment rows g, g + 8 and columns t4, t4 + 4.
    auto pair_i = [](int p) { return p < 1 ? 1 : p < 3 ? 2 : 3; };
    int fg = lane >> 2, t4 = lane & 3;
    int I = warp < 6 ? pair_i(warp) : 2 * (warp - 6);
    int J = warp < 6 ? warp - I * (I - 1) / 2 : 0;
    int pb = warp < 6 ? 16 * I * (I - 1) / 2 : 0;
    float cq[2][4] = {}, ck[2][4] = {}, cv[2][4] = {};
    // The diagonal tile: block warp / 2, rows dr + {0, 1}, columns dc + {0, 1}.
    int lt = (warp & 1) * 32 + lane, db = 16 * (warp >> 1);
    int dr = db + (lt >> 3) * 2, dc = db + (lt & 7) * 2;
    float dq[2][2] = {}, dk[2][2] = {};
    for (int e0 = 0; e0 < dh; e0 += ES) {
#pragma unroll
        for (int it = 0; it < PER; it++) {
            int i = tid + it * 256, r = i / ES, w = i - r * ES, e = e0 + w, rb = r >> 4;
            bool ok = r < L && e < dh;
            float gt = ok ? Gf[r * dh + e] : 0.0f, gb = ok ? Gf[(r & ~15) * dh + e] : 0.0f;
            float sb = __expf(gt - gb);
            fq[it] = kron_act<SILU>(fq[it]) * nq[it];
            fk[it] = kron_act<SILU>(fk[it]) * nk[it];
            fv[it] = kron_act<SILU>(fv[it]) * nv[it];
            Pq[r * XS + w] = fq[it] * sb;
            Pk[r * XS + w] = fk[it] * sb;
            Pv[r * XS + w] = fv[it];
            Rd[r * RS + w] = make_float4(fq[it], fk[it], gt, 0.0f);
#pragma unroll
            for (int bi = 1; bi < 4; bi++) {
                if (bi <= rb) continue;
                float x = ok && 16 * bi < L ? fk[it] * __expf(Gf[16 * bi * dh + e] - gt) : 0.0f;
                Pb[(8 * bi * (bi - 1) + r) * XS + w] = x;
            }
            if (!ok) continue;
            int at = r * dh + e;
            Q[at] = fq[it];
            K[at] = fk[it];
            V[at] = fv[it];
            G[at] = gt;
            bool first = seg[r] == 0, tail = seg[r] == seg[last];
            if (bwd) {
                epk[kron_pk(0, BH, bh, T, t0, dh) + at] = first ? __expf(gt) * fk[it] : 0.0f;
                epk[kron_pk(2, BH, bh, T, t0, dh) + at] = first ? __expf(gt) * fq[it] : 0.0f;
            } else {
                epk[kron_pk(1, BH, bh, T, t0, dh) + at] =
                    tail ? __expf(Gf[last * dh + e] - gt) * fk[it] : 0.0f;
            }
        }
        __syncthreads();
        // The dims-major plane of `epk`, steps fastest so the stores coalesce.
        {
            float* out = epk + kron_pk(bwd ? 1 : 0, BH, bh, T, t0, dh);
            for (int i = tid; i < ES * 64; i += blockDim.x) {
                int w = i >> 6, r = i & 63, e = e0 + w;
                if (r >= L || e >= dh) continue;
                float4 rd = Rd[r * RS + w];
                bool keep = bwd ? seg[r] == seg[last] : seg[r] == 0;
                out[e * L + r] = keep ? __expf(bwd ? Gf[last * dh + e] - rd.z : rd.z) * rd.y : 0.0f;
            }
        }
        if (e0 + ES < dh) fetch(e0 + ES);
        if (warp < 6) {
            int ra = (16 * I + fg) * XS + t4;
            KronTf aq[4], ak[4], av[4];
            kron_frag_a(aq, 0, 0, [&](int r, int j) { return Pq[ra + r * XS + j]; });
            kron_frag_a(ak, 0, 0, [&](int r, int j) { return Pk[ra + r * XS + j]; });
            kron_frag_a(av, 0, 0, [&](int r, int j) { return Pv[ra + r * XS + j]; });
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                int rj = 16 * J + 8 * hh + fg;
                KronTf bk[2] = {kron_split(Pb[(pb + rj) * XS + t4]), kron_split(Pb[(pb + rj) * XS + t4 + 4])};
                KronTf bv[2] = {kron_split(Pv[rj * XS + t4]), kron_split(Pv[rj * XS + t4 + 4])};
                kron_mma<true>(cq[hh], aq, bk);
                kron_mma<true>(ck[hh], ak, bk);
                kron_mma<true>(cv[hh], av, bv);
            }
        } else {
#pragma unroll
            for (int s = 0; s < 2; s++) {
                int ob = 16 * (I + s), ra = (ob + fg) * XS + t4;
                KronTf av[4];
                kron_frag_a(av, 0, 0, [&](int r, int j) { return Pv[ra + r * XS + j]; });
#pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    int rj = ob + 8 * hh + fg;
                    KronTf bv[2] = {kron_split(Pv[rj * XS + t4]), kron_split(Pv[rj * XS + t4 + 4])};
                    kron_mma<true>(s ? ck[hh] : cv[hh], av, bv);
                }
            }
        }
#pragma unroll 4
        for (int w = 0; w < ES; w++) {
            float4 r0 = Rd[dr * RS + w], r1 = Rd[(dr + 1) * RS + w];
            float4 j0 = Rd[dc * RS + w], j1 = Rd[(dc + 1) * RS + w];
            float x00 = j0.y * __expf(fminf(r0.z - j0.z, 0.0f));
            float x01 = j1.y * __expf(fminf(r0.z - j1.z, 0.0f));
            float x10 = j0.y * __expf(fminf(r1.z - j0.z, 0.0f));
            float x11 = j1.y * __expf(fminf(r1.z - j1.z, 0.0f));
            dq[0][0] += r0.x * x00, dk[0][0] += r0.y * x00;
            dq[0][1] += r0.x * x01, dk[0][1] += r0.y * x01;
            dq[1][0] += r1.x * x10, dk[1][0] += r1.y * x10;
            dq[1][1] += r1.x * x11, dk[1][1] += r1.y * x11;
        }
        __syncthreads();
    }
    float* N = sm;  // [64, W]: diag(β) strict(Ak ⊙ Vv), then the inverse in X
    float* X = N + 64 * W;
    float* Tm = X + 64 * W;  // [3, 16, 17]
    long long P = (long long)BH * nc * Lc * Lc, at0 = ((long long)bh * nc + c) * Lc * Lc;
    // The products' C fragments: rows fg, fg + 8 by columns 2 t4, 2 t4 + 1 of each
    // 8-wide half. Below the diagonal the warp writes all three planes and N; on it, Vv
    // goes to N for the diagonal tiles to finish.
#pragma unroll
    for (int s = 0; s < 2; s++) {
        if (warp < 6 && s) break;
        int ti = warp < 6 ? 16 * I : 16 * (I + s), tj = warp < 6 ? 16 * J : ti;
#pragma unroll
        for (int hh = 0; hh < 2; hh++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                int t = ti + fg + 8 * (q >> 1), j = tj + 8 * hh + 2 * t4 + (q & 1);
                bool in = t < L && j < L, lower = in && j < t;
                float v = lower ? (warp < 6 || !s ? cv[hh][q] : ck[hh][q]) : 0.0f;
                if (warp < 6) {
                    bool same = in && seg[t] == seg[j];
                    float a = same ? cq[hh][q] : 0.0f, kk = same ? ck[hh][q] : 0.0f;
                    if (in) {
                        long long at = at0 + t * Lc + j;
                        mats[at] = a;
                        if (full) {
                            mats[P + at] = kk;
                            mats[2 * P + at] = v;
                        }
                    }
                    N[t * W + j] = beta[t] * kk * v;
                } else {
                    if (in && full) mats[2 * P + at0 + t * Lc + j] = v;
                    N[t * W + j] = v;
                }
            }
    }
    // Zeros above the diagonal blocks.
    for (int i = tid; i < 6 * 256; i += blockDim.x) {
        int p = i >> 8, e = i & 255, J2 = pair_i(p), I2 = p - J2 * (J2 - 1) / 2;
        int t = 16 * I2 + (e >> 4), j = 16 * J2 + (e & 15);
        if (t < L && j < L) {
            long long at = at0 + t * Lc + j;
            mats[at] = 0.0f;
            if (full) {
                mats[P + at] = 0.0f;
                mats[2 * P + at] = 0.0f;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int bb = 0; bb < 2; bb++) {
            int t = dr + a, j = dc + bb;
            bool in = t < L && j < L, same = in && seg[t] == seg[j];
            float q = same && j <= t ? dq[a][bb] : 0.0f, kk = same && j < t ? dk[a][bb] : 0.0f;
            if (in) {
                long long at = at0 + t * Lc + j;
                mats[at] = q;
                if (full) mats[P + at] = kk;
            }
            N[t * W + j] *= beta[t] * kk;
        }
    __syncthreads();
    if (warp < 4) {
        int o = 16 * warp, col = lane & 15, half = lane >> 4;
        for (int i = 0; i < 16; i++) {
            float x = 0.0f;
            for (int j = col + half; j < i; j += 2) x += N[(o + i) * W + o + j] * X[(o + j) * W + o + col];
            x += __shfl_xor_sync(0xffffffffu, x, 16);
            if (half == 0) X[(o + i) * W + o + col] = col < i ? -x : (col == i ? 1.0f : 0.0f);
            __syncwarp();
        }
    }
    __syncthreads();
    for (int dist = 1; dist < 4; dist++) {
        int nblk = 4 - dist;
        for (int idx = tid; idx < nblk * 256; idx += blockDim.x) {
            int J2 = idx >> 8, e = idx & 255, r = e >> 4, cc = e & 15, I2 = J2 + dist;
            float x = 0.0f;
            for (int m = 16 * J2; m < 16 * I2; m++) x += N[(16 * I2 + r) * W + m] * X[m * W + 16 * J2 + cc];
            Tm[(J2 * 16 + r) * 17 + cc] = x;
        }
        __syncthreads();
        for (int idx = tid; idx < nblk * 256; idx += blockDim.x) {
            int J2 = idx >> 8, e = idx & 255, r = e >> 4, cc = e & 15, I2 = J2 + dist;
            float x = 0.0f;
#pragma unroll
            for (int m = 0; m < 16; m++) x += X[(16 * I2 + r) * W + 16 * I2 + m] * Tm[(J2 * 16 + m) * 17 + cc];
            X[(16 * I2 + r) * W + 16 * J2 + cc] = -x;
        }
        __syncthreads();
    }
    float* out = tinv + at0;
    for (int i = tid; i < L * L; i += blockDim.x) {
        int t = i / L, j = i - t * L;
        out[t * Lc + j] = (j >> 4) > (t >> 4) ? 0.0f : X[t * W + j];
    }
}

KRON_SILU_KERNELS(kron_pack_mats, __launch_bounds__(256, 2),
                  (const float* __restrict__ xh, const float* __restrict__ invn,
                   const float* __restrict__ g, const float* __restrict__ bc,
                   float* __restrict__ pk, float* __restrict__ epk, int bwd, int full,
                   float* __restrict__ mats, float* __restrict__ tinv, int B, int T, int H, int dh,
                   int C),
                  (xh, invn, g, bc, pk, epk, bwd, full, mats, tinv, B, T, H, dh, C))


// Every gradient of a chunk, given the state it enters with S0, the gradient wrt the
// one it ends with dS_L, u, p and dr: wrt the raw q, k, v projections (`xh`, through
// the activation) into the q/k/v columns of `dxh`, wrt fpre into `dg`, wrt the β and c logits into `dbc`, and each
// row's share of the a_log gradient into `da [rows, H]`. Grid
// (B·H, chunks): the pair matrices are staged once, then the dims go 16 at a time,
// a warp per 16 steps and 8 dims of a slab. The steps split into blocks of 16; a pair
// of steps in different blocks factors its decay through the earlier block's last
// row or the later block's first, exp(G_t - G_j) = exp(G_t - G_r) exp(G_r - G_j)
// with both factors <= 1, so those pairs are tf32 matrix products. Pairs inside a
// block take their decay one by one. The state products (S0 dout_t)_e, (S0 v_t)_e,
// (S0ᵀ (γ_t ⊙ k_t))_e, (dS_L v_t)_e and (dS_Lᵀ (γ_L/γ_t ⊙ k_t))_e are products too,
// over 16-dim tiles of v loaded one ahead, γ ⊙ k and γ_L/γ ⊙ k from the backward's
// `epk` (`kron_pack`).
#define KRON_YS 20
#define KRON_PS 24
template <bool SILU>
__device__ __forceinline__ void kron_bwd_post_t(
    const float* __restrict__ pk, const float* __restrict__ epk, const float* __restrict__ g,
    const float* __restrict__ bc, const float* __restrict__ mats, const float* __restrict__ vdm,
    const float* s0, const float* states, const float* ds_in, const float* dstates,
    const float* __restrict__ u, const float* __restrict__ p, const float* dr,
    const float* __restrict__ dytil, const float* __restrict__ invn,
    const float* __restrict__ a_log, const float* __restrict__ xh, float* dxh, float* dxo, int obf,
    float* __restrict__ dg, float* __restrict__ dbc, float* __restrict__ da, const unsigned* ready,
    int B, int T, int H, int dh, int C) {
    extern __shared__ float sm[];
    // Chunks from the last, in the order the scan finishes them.
    int nc = gridDim.y, c = nc - 1 - blockIdx.y;
    int bh = blockIdx.x, b = bh / H, h = bh - b * H, BH = B * H, d = H * dh;
    int t0 = c * C, L = min(C, T - t0), Lc = min(C, T), last = L - 1;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarp = blockDim.x >> 5;
    const int ES = KRON_SLAB, YS = KRON_YS, PS = KRON_PS, PL = 64 * KRON_PS;
    long long sz = (long long)dh * dh;
    int ntri = Lc * (Lc + 1) / 2, slab = Lc * ES, nb = (L + 15) >> 4;
    int* seg = (int*)sm;
    float* Qp = sm + 64;          // the slab's q, k, v, dout, G, [64, PS]
    float* Kp = Qp + PL;
    float* Vp = Kp + PL;
    float* Dp = Vp + PL;
    float* Gp = Dp + PL;
    float* Ej = Gp + PL;          // exp(G_l - G_j), l the last row of j's block
    float* Es = Ej + PL;          // exp(G_s - G_r), r the first row of s's block
    float* Yd = Qp;               // over the planes: a tile of dout, v, γ ⊙ k,
    float* Yv = Yd + 64 * YS;     // γ_L/γ ⊙ k, [64, YS], and of S0 and dS_L's rows
    float* Yg = Yv + 64 * YS;     // and columns on the slab, [16 v, PS]
    float* Yl = Yg + 64 * YS;
    float* M0r = Yl + 64 * YS;
    float* M0c = M0r + 16 * PS;
    float* M1r = M0c + 16 * PS;
    float* M1c = M1r + 16 * PS;
    float* xs = Es + PL;          // [4, 16]: the last row's extra G terms per block of rows
    float* dGs = xs + 64;         // dG of the slab, [Lc, 16]
    float* Aq = dGs + slab;       // the pair matrices, lower triangles; Akk without its
    float* Ak = Aq + ntri;        // diagonal, Avv and Vd masked to pairs of one segment
    float* Vv = Ak + ntri;
    float* Vd = Vv + ntri;
    float* su = Vd + ntri;        // [Lc]
    float* sdp = su + Lc;         // -β dr
    float* dot = sdp + Lc;        // [dh]: dS_L · S0 per key row
    float* xdot = dot + KRON_MAX_DH;  // [2, 3, 64]: the unit q, k, v · their gradients,
    float* gsum = xdot + 6 * 64;      // by half of the slab; [64]: dg · g per step
    long long n0 = (long long)b * T + t0, sb = (long long)bh * T + t0;
    const float* Q = pk + kron_pk(0, BH, bh, T, t0, dh);
    const float* K = pk + kron_pk(1, BH, bh, T, t0, dh);
    const float* V = pk + kron_pk(2, BH, bh, T, t0, dh);
    const float* G = pk + kron_pk(3, BH, bh, T, t0, dh);
    const float* Dy = dytil + n0 * d + h * dh;
    const float* M0 = kron_plane(mats, 0, BH, bh, c, nc, Lc);
    const float* M1 = kron_plane(mats, 1, BH, bh, c, nc, Lc);
    const float* M2 = kron_plane(mats, 2, BH, bh, c, nc, Lc);
    const float* M3 = kron_plane(vdm, 0, BH, bh, c, nc, Lc);
    const float* S0 = kron_entry(s0, states, bh, c, nc, sz);
    const float* dSC = c < nc - 1 ? dstates + ((long long)bh * (nc - 1) + c) * sz
                                  : (ds_in ? ds_in + bh * sz : nullptr);
    float ga = expf(a_log[h]), iga = 1.0f / ga;

    kron_segments(g, n0, d, L, seg);
    // Four columns of a row to a slot, every slot's loads issued before any store.
    if ((Lc & 3) == 0 && kron_aligned(mats, 16) && kron_aligned(vdm, 16)) {
        const int NS = 64 * 16 / KRON_POST_THREADS;
        float4 m[NS][4];
#pragma unroll
        for (int u = 0; u < NS; u++) {
            int s = tid + u * KRON_POST_THREADS, t = s >> 4, j4 = (s & 15) * 4, at = t * Lc + j4;
            if (t < L && j4 <= t) {
                m[u][0] = *(const float4*)(M0 + at);
                m[u][1] = *(const float4*)(M1 + at);
                m[u][2] = *(const float4*)(M2 + at);
                m[u][3] = *(const float4*)(M3 + at);
            }
        }
        auto el = [](float4 v, int e) { return e == 0 ? v.x : e == 1 ? v.y : e == 2 ? v.z : v.w; };
#pragma unroll
        for (int u = 0; u < NS; u++) {
            int s = tid + u * KRON_POST_THREADS, t = s >> 4, j4 = (s & 15) * 4;
            if (t >= L || j4 > t) continue;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int j = j4 + e, k = kron_tri(t, j);
                if (j > t) break;
                bool same = seg[j] == seg[t];
                Aq[k] = el(m[u][0], e);
                Ak[k] = j < t ? el(m[u][1], e) : 0.0f;
                Vv[k] = same ? el(m[u][2], e) : 0.0f;
                Vd[k] = same ? el(m[u][3], e) : 0.0f;
            }
        }
    } else
        for (int t = warp; t < L; t += nwarp)
            for (int j = lane; j <= t; j += 32) {
                int at = t * Lc + j, k = kron_tri(t, j);
                bool same = seg[j] == seg[t];
                Aq[k] = M0[at];
                Ak[k] = j < t ? M1[at] : 0.0f;
                Vv[k] = same ? M2[at] : 0.0f;
                Vd[k] = same ? M3[at] : 0.0f;
            }
    // The scan's dr and chunk-end gradients from here on.
    kron_await(ready, bh * nc + c, KRON_CLUSTER);
    for (int t = tid; t < L; t += blockDim.x) {
        su[t] = u[sb + t];
        sdp[t] = -kron_sigmoid(bc[(n0 + t) * 2 * H + h]) * dr[sb + t];
    }
    for (int i = tid; i < 7 * 64; i += blockDim.x) xdot[i] = 0.0f;
    __syncthreads();

    // dβ = -dr · y with y_t = p_t + Σ_{j<t} Akk_tj Avv_tj u_j, dc = dr, both through
    // their sigmoids to the logits.
    for (int t = tid; t < L; t += blockDim.x) {
        float y = p[sb + t];
        for (int j = 0; j < t; j++) y += Ak[kron_tri(t, j)] * Vv[kron_tri(t, j)] * su[j];
        float r = dr[sb + t];
        long long i = (n0 + t) * 2 * H + h;
        float beta = kron_sigmoid(bc[i]), cg = kron_sigmoid(bc[i + H]);
        dbc[i] = -r * y * beta * (1.0f - beta);
        dbc[i + H] = r * cg * (1.0f - cg);
    }

    // The tile loads: four steps (tid / 16 + 16i) of one dim (tid % 16) of dout, v
    // and γ ⊙ k, the transposed for γ_L/γ ⊙ k (dims-major in `epk`), and one element
    // of each state slice.
    int yw = tid & 15, yt = tid >> 4;
    const float* Eg = epk + kron_pk(0, BH, bh, T, t0, dh);
    const float* El = epk + kron_pk(1, BH, bh, T, t0, dh);
    // With vq the step-major tiles go as float4 over four dims of step tid / 4, and
    // the dims-major one over four steps of dim tid / 16.
    bool vq = (dh & 3) == 0 && (L & 3) == 0 && kron_aligned(pk, 16) && kron_aligned(epk, 16) &&
              kron_aligned(dytil, 16);
    int ft = tid >> 2, fw = (tid & 3) * 4, lv = tid >> 4, lt = (tid & 15) * 4;
    float pd[4], pv[4], pg[4], pl[4], pm[4];
    auto fetch = [&](int v0, int e0) {
        if (vq) {
            int v = v0 + fw, at = ft * dh + v;
            bool ok = v < dh && ft < L, okl = v0 + lv < dh && lt < L;
            float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a = ok ? *(const float4*)(Dy + (long long)ft * d + v) : z;
            float4 b = ok ? *(const float4*)(V + at) : z;
            float4 c = ok ? *(const float4*)(Eg + at) : z;
            float4 e = okl ? *(const float4*)(El + (v0 + lv) * L + lt) : z;
            pd[0] = a.x, pd[1] = a.y, pd[2] = a.z, pd[3] = a.w;
            pv[0] = b.x, pv[1] = b.y, pv[2] = b.z, pv[3] = b.w;
            pg[0] = c.x, pg[1] = c.y, pg[2] = c.z, pg[3] = c.w;
            pl[0] = e.x, pl[1] = e.y, pl[2] = e.z, pl[3] = e.w;
        } else {
            int v = v0 + yw, vt = v0 + yt;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int t = yt + 16 * i, at = t * dh + v, tw = yw + 16 * i;
                bool ok = v < dh && t < L;
                pd[i] = ok ? Dy[(long long)t * d + v] : 0.0f;
                pv[i] = ok ? V[at] : 0.0f;
                pg[i] = ok ? Eg[at] : 0.0f;
                pl[i] = vt < dh && tw < L ? El[vt * L + tw] : 0.0f;
            }
        }
        bool row = v0 + yw < dh && e0 + yt < dh, col = v0 + yt < dh && e0 + yw < dh;
        int ra = (e0 + yt) * dh + v0 + yw, ca = (v0 + yt) * dh + e0 + yw;
        pm[0] = S0 && row ? S0[ra] : 0.0f;
        pm[1] = S0 && col ? S0[ca] : 0.0f;
        pm[2] = dSC && row ? dSC[ra] : 0.0f;
        pm[3] = dSC && col ? dSC[ca] : 0.0f;
    };
    bool any = S0 || dSC;
    if (any) fetch(0, 0);

    // The warp's tile: rows r0, r0 + 8 and columns c0, c0 + 1 of its accumulators,
    // B fragments from column bn.
    int bt = warp >> 1, eh = warp & 1, gq = lane >> 2, t4 = lane & 3;
    int r0 = bt * 16 + gq, r1 = r0 + 8, c0 = eh * 8 + 2 * t4, bn = eh * 8 + gq;
    bool live = bt < nb;
    int tr0 = kron_tri(r0, 0), tr1 = kron_tri(r1, 0);

    for (int e0 = 0; e0 < dh; e0 += ES) {
        int E = min(ES, dh - e0);

        float s0d[4] = {}, s0v[4] = {}, s0k[4] = {}, s1v[4] = {}, s1k[4] = {}, sdot = 0.0f;
        for (int v0 = 0; any && v0 < dh; v0 += 16) {
            sdot += pm[0] * pm[2];
            if (vq) {
                *(float4*)(Yd + ft * YS + fw) = make_float4(pd[0], pd[1], pd[2], pd[3]);
                *(float4*)(Yv + ft * YS + fw) = make_float4(pv[0], pv[1], pv[2], pv[3]);
                *(float4*)(Yg + ft * YS + fw) = make_float4(pg[0], pg[1], pg[2], pg[3]);
#pragma unroll
                for (int i = 0; i < 4; i++) Yl[(lt + i) * YS + lv] = pl[i];
            } else
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    int ti = yt + 16 * i, tw = yw + 16 * i;
                    Yd[ti * YS + yw] = pd[i];
                    Yv[ti * YS + yw] = pv[i];
                    Yg[ti * YS + yw] = pg[i];
                    Yl[tw * YS + yt] = pl[i];
                }
            M0r[yw * PS + yt] = pm[0];
            M0c[yt * PS + yw] = pm[1];
            M1r[yw * PS + yt] = pm[2];
            M1c[yt * PS + yw] = pm[3];
            __syncthreads();
            // The next tile, or the next slab's first.
            if (v0 + 16 < dh) fetch(v0 + 16, e0);
            else if (e0 + ES < dh) fetch(0, e0 + ES);
            if (live)
#pragma unroll
                for (int kk = 0; kk < 16; kk += 8) {
                    KronTf ad[4], av[4], ag[4], al[4], b0r[2], b0c[2], b1r[2], b1c[2];
                    auto y = [&](const float* Y) { return [=](int r, int k) { return Y[r * YS + kk + k]; }; };
                    kron_frag_a(ad, r0, t4, y(Yd));
                    kron_frag_a(av, r0, t4, y(Yv));
                    kron_frag_a(ag, r0, t4, y(Yg));
                    kron_frag_a(al, r0, t4, y(Yl));
                    int k0 = (kk + t4) * PS + bn, k1 = k0 + 4 * PS;
                    b0r[0] = kron_split(M0r[k0]), b0r[1] = kron_split(M0r[k1]);
                    b0c[0] = kron_split(M0c[k0]), b0c[1] = kron_split(M0c[k1]);
                    b1r[0] = kron_split(M1r[k0]), b1r[1] = kron_split(M1r[k1]);
                    b1c[0] = kron_split(M1c[k0]), b1c[1] = kron_split(M1c[k1]);
                    kron_mma<false>(s0d, ad, b0r);
                    kron_mma<false>(s0v, av, b0r);
                    kron_mma<false>(s0k, ag, b0c);
                    kron_mma<false>(s1v, av, b1r);
                    kron_mma<false>(s1k, al, b1c);
                }
            __syncthreads();
        }
        // dS_L · S0 on the slab's key rows, for the last row's G term.
        sdot = kron_row16_sum(sdot);
        if (any && yw == 0 && e0 + yt < dh) dot[e0 + yt] = sdot;

        // The slab's planes, over the tiles: with vq four dims of step tid / 4.
        if (vq) {
            int t = ft, e = fw, at = t * dh + e0 + e, pi = t * PS + e, la = t | 15, rb = t & ~15;
            bool ok = t < L && e < E, okl = ok && la < L;
            float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 gg = ok ? *(const float4*)(G + at) : z;
            float4 gl = okl ? *(const float4*)(G + la * dh + e0 + e) : z;
            float4 gr = ok ? *(const float4*)(G + rb * dh + e0 + e) : z;
            *(float4*)(Qp + pi) = ok ? *(const float4*)(Q + at) : z;
            *(float4*)(Kp + pi) = ok ? *(const float4*)(K + at) : z;
            *(float4*)(Vp + pi) = ok ? *(const float4*)(V + at) : z;
            *(float4*)(Dp + pi) = ok ? *(const float4*)(Dy + (long long)t * d + e0 + e) : z;
            *(float4*)(Gp + pi) = gg;
            *(float4*)(Ej + pi) = okl ? make_float4(__expf(gl.x - gg.x), __expf(gl.y - gg.y), __expf(gl.z - gg.z),
                                                    __expf(gl.w - gg.w))
                                      : z;
            *(float4*)(Es + pi) = ok ? make_float4(__expf(gg.x - gr.x), __expf(gg.y - gr.y), __expf(gg.z - gr.z),
                                                   __expf(gg.w - gr.w))
                                     : z;
        } else
#pragma unroll
        for (int i = tid; i < 64 * ES; i += KRON_POST_THREADS) {
            int t = i >> 4, e = i & 15, at = t * dh + e0 + e, pi = t * PS + e;
            bool ok = t < L && e < E;
            int la = (t | 15), rb = t & ~15;
            float gg = ok ? G[at] : 0.0f;
            Qp[pi] = ok ? Q[at] : 0.0f;
            Kp[pi] = ok ? K[at] : 0.0f;
            Vp[pi] = ok ? V[at] : 0.0f;
            Dp[pi] = ok ? Dy[(long long)t * d + e0 + e] : 0.0f;
            Gp[pi] = gg;
            Ej[pi] = ok && la < L ? __expf(G[la * dh + e0 + e] - gg) : 0.0f;
            Es[pi] = ok ? __expf(gg - G[rb * dh + e0 + e]) : 0.0f;
        }
        __syncthreads();

        if (live) {
            float Q1[4] = {}, K1[4] = {}, Q2[4] = {}, K2[4] = {}, dw[4] = {}, dv1[4] = {}, dv2[4] = {};
            float gt[4];
#pragma unroll
            for (int i = 0; i < 4; i++) gt[i] = Gp[(i < 2 ? r0 : r1) * PS + c0 + (i & 1)];
            bool in0 = r0 < L, in1 = r1 < L;

            // Earlier blocks a: Q1 and K1 through Vd and Avv with the keys decayed to
            // a's last row, Akk's share of the value gradient.
            for (int a = 0; a < bt; a++) {
                float PA[4] = {}, PB[4] = {};
#pragma unroll
                for (int kk = 0; kk < 16; kk += 8) {
                    int j0 = a * 16 + kk + t4;
                    KronTf avd[4], avv[4], aak[4], bk[2], bv[2];
                    auto tri = [&](const float* W) {
                        return [=](int r, int j) { return (r == r0 ? in0 : in1) ? W[(r == r0 ? tr0 : tr1) + j] : 0.0f; };
                    };
                    kron_frag_a(avd, r0, j0, tri(Vd));
                    kron_frag_a(avv, r0, j0, tri(Vv));
                    kron_frag_a(aak, r0, j0, tri(Ak));
#pragma unroll
                    for (int x = 0; x < 2; x++) {
                        int j = j0 + 4 * x, pi = j * PS + bn;
                        bk[x] = kron_split(su[j] * Kp[pi] * Ej[pi]);
                        bv[x] = kron_split(su[j] * Vp[pi]);
                    }
                    kron_mma<true>(PA, avd, bk);
                    kron_mma<true>(PB, avv, bk);
                    kron_mma<false>(dv1, aak, bv);
                }
                int la = a * 16 + 15;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    int t = i < 2 ? r0 : r1, e = c0 + (i & 1);
                    float f = t < L ? __expf(gt[i] - Gp[la * PS + e]) : 0.0f;
                    Q1[i] += f * PA[i];
                    K1[i] += f * PB[i];
                }
            }
            // Later blocks: Q2 and K2 through Vdᵀ and Avvᵀ with the queries and keys
            // decayed from the block's first row, the readout's value gradient through
            // Aqkᵀ, Akk's share from the later step.
            for (int bb = bt + 1; bb < nb; bb++) {
                float PQ[4] = {}, PK[4] = {};
#pragma unroll
                for (int kk = 0; kk < 16; kk += 8) {
                    int s0i = bb * 16 + kk + t4;
                    KronTf avd[4], avv[4], aaq[4], aak[4], bq[2], bk[2], bd[2], bv[2];
                    auto trT = [&](const float* W) {
                        return [=](int r, int s) { return s < L ? W[kron_tri(s, r)] : 0.0f; };
                    };
                    kron_frag_a(avd, r0, s0i, trT(Vd));
                    kron_frag_a(avv, r0, s0i, trT(Vv));
                    kron_frag_a(aaq, r0, s0i, trT(Aq));
                    kron_frag_a(aak, r0, s0i, trT(Ak));
#pragma unroll
                    for (int x = 0; x < 2; x++) {
                        int s = s0i + 4 * x, pi = s * PS + bn;
                        float sd = s < L ? sdp[s] : 0.0f;
                        bq[x] = kron_split(Qp[pi] * Es[pi]);
                        bk[x] = kron_split(sd * Kp[pi] * Es[pi]);
                        bd[x] = kron_split(Dp[pi]);
                        bv[x] = kron_split(sd * Vp[pi]);
                    }
                    kron_mma<true>(PQ, avd, bq);
                    kron_mma<true>(PK, avv, bk);
                    kron_mma<false>(dw, aaq, bd);
                    kron_mma<false>(dv2, aak, bv);
                }
                int rb = bb * 16;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    int t = i < 2 ? r0 : r1, e = c0 + (i & 1);
                    float f = t < L ? __expf(Gp[rb * PS + e] - gt[i]) : 0.0f;
                    Q2[i] += f * PQ[i];
                    K2[i] += f * PK[i];
                }
            }
            // The block itself: the undecayed terms as products over j <= t (s >= t),
            // the decayed ones pair by pair.
#pragma unroll
            for (int kk = 0; kk < 16; kk += 8) {
                int j0 = bt * 16 + kk + t4;
                KronTf aak[4], aaq[4], akT[4], bv[2], bd[2], bs[2];
                auto low = [&](const float* W) {
                    return [=](int r, int j) { return j <= r && r < L ? W[(r == r0 ? tr0 : tr1) + j] : 0.0f; };
                };
                auto up = [&](const float* W) {
                    return [=](int r, int s) { return r <= s && s < L ? W[kron_tri(s, r)] : 0.0f; };
                };
                kron_frag_a(aak, r0, j0, low(Ak));
                kron_frag_a(aaq, r0, j0, up(Aq));
                kron_frag_a(akT, r0, j0, up(Ak));
#pragma unroll
                for (int x = 0; x < 2; x++) {
                    int j = j0 + 4 * x, pi = j * PS + bn;
                    bool in = j < L;
                    bv[x] = kron_split(in ? su[j] * Vp[pi] : 0.0f);
                    bd[x] = kron_split(Dp[pi]);
                    bs[x] = kron_split(in ? sdp[j] * Vp[pi] : 0.0f);
                }
                kron_mma<false>(dv1, aak, bv);
                kron_mma<false>(dw, aaq, bd);
                kron_mma<false>(dv2, akT, bs);
            }
            int jend = min(bt * 16 + 16, L);
            for (int j = bt * 16; j < jend; j++) {
                float uj = su[j], sj = sdp[j];
                float2 kj = *(const float2*)(Kp + j * PS + c0), qj = *(const float2*)(Qp + j * PS + c0),
                       gj = *(const float2*)(Gp + j * PS + c0);
                float k2[2] = {kj.x, kj.y}, q2[2] = {qj.x, qj.y}, g2[2] = {gj.x, gj.y};
                int tj = kron_tri(j, 0);
                // j as the earlier step of row t (j <= t), and as the later (j >= t).
                float lo[2][2], hi[2][2];
                lo[0][0] = j <= r0 && in0 ? Vd[tr0 + j] : 0.0f;
                lo[0][1] = j <= r0 && in0 ? Vv[tr0 + j] : 0.0f;
                lo[1][0] = j <= r1 && in1 ? Vd[tr1 + j] : 0.0f;
                lo[1][1] = j <= r1 && in1 ? Vv[tr1 + j] : 0.0f;
                hi[0][0] = r0 <= j ? Vd[tj + r0] : 0.0f;
                hi[0][1] = r0 <= j ? sj * Vv[tj + r0] : 0.0f;
                hi[1][0] = r1 <= j ? Vd[tj + r1] : 0.0f;
                hi[1][1] = r1 <= j ? sj * Vv[tj + r1] : 0.0f;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    int w = i >> 1, x = i & 1;
                    // G falls along the chunk: one of the two decays is 1.
                    // One of lo and hi is 0 unless j = t, where the decay is 1: both take
                    // exp(-|G_t - G_j|).
                    float ex = __expf(-fabsf(gt[i] - g2[x])), kx = k2[x] * ex, kd = uj * kx;
                    Q1[i] += lo[w][0] * kd;
                    K1[i] += lo[w][1] * kd;
                    Q2[i] += hi[w][0] * (q2[x] * ex);
                    K2[i] += hi[w][1] * kx;
                }
            }

            bool tl0 = dSC != nullptr;
            float xd[2][3] = {}, xt[2] = {};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int t = i < 2 ? r0 : r1, e = c0 + (i & 1);
                if (t >= L || e >= E) continue;
                long long n = n0 + t;
                int col = h * dh + e0 + e, st = seg[t];
                float sdt = sdp[t], sut = su[t], gte = gt[i];
                float qt = Qp[t * PS + e], kt = Kp[t * PS + e];
                bool first = S0 && st == 0, tail = tl0 && st == seg[last];
                float gam = first ? __expf(gte) : 0.0f;
                float k1 = K1[i] * sdt, q2 = Q2[i] * sut, k2 = K2[i] * sut;
                float dkup = s0v[i] * sdt;
                float dk = k1 + q2 + k2 + gam * dkup;
                float dG = qt * Q1[i] + kt * k1 - kt * (q2 + k2) + gam * (kt * dkup + qt * s0d[i]);
                float dwc = dw[i], dvc = sdt * dv1[i] + sut * dv2[i] + sdt * s0k[i];
                // The terms through the chunk's final state.
                if (tail) {
                    float tau = __expf(Gp[last * PS + e] - gte), dkt = s1v[i] * sut;
                    dk += tau * dkt;
                    dG -= tau * kt * dkt;
                    dwc += s1k[i];
                    xt[i & 1] += tau * kt * dkt;
                }
                float dq = Q1[i] + gam * s0d[i], dv = sut * dwc + dvc;
                dxh[n * 4 * d + col] = dq;
                dxh[n * 4 * d + d + col] = dk;
                dxh[n * 4 * d + 2 * d + col] = dv;
                dGs[t * ES + e] = dG;
                xd[i >> 1][0] += qt * dq;
                xd[i >> 1][1] += kt * dk;
                xd[i >> 1][2] += Vp[t * PS + e] * dv;
            }
#pragma unroll
            for (int w = 0; w < 2; w++)
#pragma unroll
                for (int part = 0; part < 3; part++) {
                    float x = xd[w][part];
                    x += __shfl_xor_sync(0xffffffffu, x, 1);
                    x += __shfl_xor_sync(0xffffffffu, x, 2);
                    int t = w ? r1 : r0;
                    if (t4 == 0 && t < L) xdot[(eh * 3 + part) * 64 + t] += x;
                }
#pragma unroll
            for (int x = 0; x < 2; x++) {
                float v = xt[x];
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (gq == 0) xs[bt * 16 + c0 + x] = v;
            }
        }
        __syncthreads();

        // dg is dG summed from the right, the last row also taking the terms through
        // γ_L in the final state: Σ_v dS_L ⊙ (γ_L S0 + Σ_s γ_L/γ_s k_s u_s v_sᵀ). A
        // warp per dim, lanes on steps lane and lane + 32. It leaves as the gradient wrt
        // fpre, g = -a softplus(fpre) making sigmoid(fpre) = -expm1(g / a); reset rows
        // take none.
        for (int e = warp; e < E; e += nwarp) {
            int ta = lane, tb = lane + 32;
            float xa = ta < L ? dGs[ta * ES + e] : 0.0f, xb = tb < L ? dGs[tb * ES + e] : 0.0f;
            float extra = 0.0f;
            if (dSC) {
                for (int q = 0; q < nb; q++) extra += xs[q * 16 + e];
                if (S0 && seg[last] == 0) extra += __expf(Gp[last * PS + e]) * dot[e0 + e];
            }
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                float ya = __shfl_down_sync(0xffffffffu, xa, o), yb = __shfl_down_sync(0xffffffffu, xb, o);
                if (lane + o < 32) xa += ya, xb += yb;
            }
            float rest = __shfl_sync(0xffffffffu, xb, 0);
#pragma unroll
            for (int x = 0; x < 2; x++) {
                int t = x ? tb : ta;
                if (t >= L) continue;
                // g from its sum; a step that starts a segment is a reset.
                bool reset = t == 0 ? seg[0] > 0 : seg[t] != seg[t - 1];
                float gv = Gp[t * PS + e] - (t ? Gp[(t - 1) * PS + e] : 0.0f);
                float dge = reset ? 0.0f : extra + (x ? xb : xa + rest);
                // Back into dGs (this warp's column, read above), stored by rows below.
                dGs[t * ES + e] = ga * dge * expm1f(gv * iga);
                Es[e * 64 + t] = dge * gv;
            }
        }
        __syncthreads();
        // dg a row of the slab at a time, so the stores coalesce; Es is free until the
        // next slab's planes are staged.
        for (int i = tid; i < L * E; i += blockDim.x) {
            int t = E == ES ? i / ES : i / E, e = i - t * E;
            dg[(n0 + t) * d + h * dh + e0 + e] = dGs[t * ES + e];
        }
        for (int t = tid; t < L; t += blockDim.x) {
            float x = 0.0f;
            for (int e = 0; e < E; e++) x += Es[e * 64 + t];
            gsum[t] += x;
        }
        __syncthreads();
    }

    // The norms' backward, d(a / |a|) = (da - â (â · da)) / |a|, on the rows just
    // written, then through the activation a = act(x) to the raw x in `xh`: a warp per
    // NR (step, part) rows, four dims to a lane, every row's loads issued before the
    // first store.
    const int NR = 4;
    bool v4 = (dh & 3) == 0 && dh <= 128 && kron_aligned(pk, 16) && kron_aligned(dxh, 16) &&
              kron_aligned(dxo, obf ? 8 : 16) && kron_aligned(xh, 16);
    for (int r0 = warp * NR; r0 < 3 * L; r0 += nwarp * NR) {
        float4 xv[NR], dv[NR], rv[NR];
        float iv[NR], dt[NR];
        int e4 = 4 * lane;
        bool on = v4 ? e4 < dh : lane < dh;
#pragma unroll
        for (int u = 0; u < NR; u++) {
            int r = min(r0 + u, 3 * L - 1), t = r / 3, part = r - 3 * t;
            const float* xr = pk + kron_pk(part, BH, bh, T, t0 + t, dh);
            long long ro = (n0 + t) * 4 * d + part * d + h * dh;
            const float* dx = dxh + ro;
            iv[u] = invn[(n0 + t) * 3 * H + part * H + h];
            dt[u] = xdot[part * 64 + t] + xdot[(3 + part) * 64 + t];
            if (v4) {
                float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                xv[u] = on ? *(const float4*)(xr + e4) : z;
                dv[u] = on ? *(const float4*)(dx + e4) : z;
                rv[u] = on && SILU ? *(const float4*)(xh + ro + e4) : z;
            }
        }
#pragma unroll
        for (int u = 0; u < NR; u++) {
            int r = r0 + u, t = r / 3, part = r - 3 * t;
            if (r >= 3 * L) break;
            long long at = (n0 + t) * 4 * d + part * d + h * dh;
            const float* dx = dxh + at;
            float s = iv[u], m = dt[u];
            // Into `dxo`, at the q/k/v/o GEMM's width (bf16 with `obf`).
            if (v4) {
                if (on)
                    kron_put4(dxo, at + e4,
                              make_float4(s * (dv[u].x - xv[u].x * m) * kron_act_grad<SILU>(rv[u].x),
                                          s * (dv[u].y - xv[u].y * m) * kron_act_grad<SILU>(rv[u].y),
                                          s * (dv[u].z - xv[u].z * m) * kron_act_grad<SILU>(rv[u].z),
                                          s * (dv[u].w - xv[u].w * m) * kron_act_grad<SILU>(rv[u].w)),
                              obf);
            } else {
                const float* xr = pk + kron_pk(part, BH, bh, T, t0 + t, dh);
                for (int e = lane; e < dh; e += 32)
                    kron_put(dxo, at + e, s * (dx[e] - xr[e] * m) * kron_act_grad<SILU>(xh[at + e]), obf);
            }
        }
    }
    for (int t = tid; t < L; t += blockDim.x) da[(n0 + t) * H + h] = gsum[t];
    if (ready && bh == BH - 1 && c == 0) kron_pdl_wait();
}

KRON_SILU_KERNELS(kron_bwd_post, __launch_bounds__(KRON_POST_THREADS),
                  (const float* __restrict__ pk, const float* __restrict__ epk,
                   const float* __restrict__ g, const float* __restrict__ bc,
                   const float* __restrict__ mats, const float* __restrict__ vdm, const float* s0,
                   const float* states, const float* ds_in, const float* dstates,
                   const float* __restrict__ u, const float* __restrict__ p, const float* dr,
                   const float* __restrict__ dytil, const float* __restrict__ invn,
                   const float* __restrict__ a_log, const float* __restrict__ xh, float* dxh,
                   float* dxo, int obf, float* __restrict__ dg, float* __restrict__ dbc,
                   float* __restrict__ da, const unsigned* ready, int B, int T, int H, int dh, int C),
                  (pk, epk, g, bc, mats, vdm, s0, states, ds_in, dstates, u, p, dr, dytil, invn,
                   a_log, xh, dxh, dxo, obf, dg, dbc, da, ready, B, T, H, dh, C))

#undef KRON_YS
#undef KRON_PS
#endif // MMA_TF32

// hc = σ(o) ⊙ γ ⊙ ytil / rms(ytil), the RMS taken per head, bf16 with `hbf`. One warp
// per (row, head).
extern "C" __global__ void kron_out_fwd(const float* __restrict__ ytil,
                                        const float* __restrict__ gamma,
                                        const float* __restrict__ xh, float* __restrict__ hc, int hbf,
                                        int rows, int H, int dh, float eps) {
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (w >= rows * H) return;
    int n = w / H, h = w - n * H, d = H * dh;
    long long base = (long long)n * d + h * dh;
    float ss = 0.0f;
    for (int e = lane; e < dh; e += 32) ss += ytil[base + e] * ytil[base + e];
    float r = rsqrtf(kron_warp_sum(ss) / dh + eps);
    const float* o = xh + (long long)n * 4 * d + 3 * d + h * dh;
    for (int e = lane; e < dh; e += 32)
        kron_put(hc, base + e, kron_sigmoid(o[e]) * gamma[h * dh + e] * ytil[base + e] * r, hbf);
}

// Backward of `kron_out_fwd`: `dytil`, the o-gate pre-activation gradient into the o
// columns of `dxh`, and each row's γ gradient into `dgamma [rows, H·dh]`.
extern "C" __global__ void kron_out_bwd(const float* __restrict__ ytil,
                                        const float* __restrict__ gamma,
                                        const float* __restrict__ xh,
                                        const float* __restrict__ dhc, float* __restrict__ dytil,
                                        float* __restrict__ dxh, int obf, float* __restrict__ dgamma,
                                        int rows, int H, int dh, float eps) {
    // `dxh`'s o columns go at the q/k/v/o GEMM's width: bf16 with `obf`.
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (w >= rows * H) return;
    int n = w / H, h = w - n * H, d = H * dh;
    long long base = (long long)n * d + h * dh;
    float ss = 0.0f;
    for (int e = lane; e < dh; e += 32) ss += ytil[base + e] * ytil[base + e];
    float r = rsqrtf(kron_warp_sum(ss) / dh + eps);
    long long ob = (long long)n * 4 * d + 3 * d + h * dh;
    float dot = 0.0f;
    for (int e = lane; e < dh; e += 32) {
        float y = ytil[base + e], ga = gamma[h * dh + e], s = kron_sigmoid(xh[ob + e]);
        float dh_ = dhc[base + e];
        kron_put(dxh, ob + e, dh_ * ga * y * r * s * (1.0f - s), obf);
        float dyhat = dh_ * s;
        dgamma[base + e] = dyhat * y * r;
        dot += ga * dyhat * y;
    }
    dot = kron_warp_sum(dot);
    for (int e = lane; e < dh; e += 32) {
        float y = ytil[base + e];
        float a = gamma[h * dh + e] * dhc[base + e] * kron_sigmoid(xh[ob + e]);
        dytil[base + e] = r * a - r * r * r * y * dot / dh;
    }
}
#endif // !MLSTM_SPEC
