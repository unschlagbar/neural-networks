// None of this is in an mLSTM kernel specialized to its shape (`MLSTM_SPEC`, see
// `Kernels::mlstm_specialized`): that module builds one kernel, and the Kron
// templates would otherwise make every such build several times slower.
#if !MLSTM_SPEC
// KronLSTM (NX-AI, arXiv 2610.26834): a matrix memory written by the gated
// Kronecker delta rule. Per head, with S [dk, dv] (rows are key dims), unit-norm
// q, k, v (SiLU'd first, as the reference does), per-key log decay g, erase gate β
// and write gate c:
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
#define KRON_MAX_DH 160

__device__ __forceinline__ float kron_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float kron_softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

// SiLU, on the raw q, k, v projections before their L2 norm. SiLU(0) = 0 keeps
// padding 0.
__device__ __forceinline__ float kron_silu(float x) { return x / (1.0f + __expf(-x)); }

// d SiLU / dx at the raw projection x.
__device__ __forceinline__ float kron_silu_grad(float x) {
    float s = 1.0f / (1.0f + __expf(-x));
    return s * (1.0f + x * (1.0f - s));
}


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

// Inverse L2 norms of the SiLU'd q, k, v per (row, head) into `invn [rows, 3H]`
// (skipped when it is null), and the log decay g = -exp(a_log[h]) · softplus(fpre) into
// `g [rows, H·dh]`, or `reset_g` on the rows whose `mask` entry is set (a null mask
// marks none). One warp per (row, head).
extern "C" __global__ void kron_prep_fwd(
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
            float q = kron_silu(row[e]), k = kron_silu(row[d + e]),
                  v = kron_silu(row[2 * d + e]);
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
// segment, E2 = γ_L/γ ⊙ k on its last, 0 elsewhere. E2 is stored dims-major within
// its chunk, `[dh, L]`; E3 only with `bwd`. Grid (B·H, chunks).
extern "C" __global__ void kron_pack(
    const float* __restrict__ xh, const float* __restrict__ invn, const float* __restrict__ g,
    float* __restrict__ pk, float* __restrict__ epk, int bwd, int B, int T, int H, int dh, int C) {
    __shared__ int seg[64];
    __shared__ float Gs[64 * KRON_MAX_DH];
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
        float q = kron_silu(row[e]) * nr[h], k = kron_silu(row[d + e]) * nr[H + h];
        float gt = Gs[i];
        long long at = kron_pk(0, BH, bh, T, t0, dh) + i;
        pk[at] = q;
        pk[kron_pk(1, BH, bh, T, t0, dh) + i] = k;
        pk[kron_pk(2, BH, bh, T, t0, dh) + i] = kron_silu(row[2 * d + e]) * nr[2 * H + h];
        pk[kron_pk(3, BH, bh, T, t0, dh) + i] = gt;
        if (!epk) continue;
        bool first = seg[t] == 0;
        float gm = __expf(gt);
        epk[at] = first ? gm * k : 0.0f;
        if (bwd) epk[kron_pk(2, BH, bh, T, t0, dh) + i] = first ? gm * q : 0.0f;
    }
    if (!epk) return;
    // The dims-major plane, steps fastest so the stores coalesce; k is read back.
    __syncthreads();
    const float* K = pk + kron_pk(1, BH, bh, T, t0, dh);
    float* out = epk + kron_pk(1, BH, bh, T, t0, dh);
    float rl = 1.0f / L;
    for (int i = threadIdx.x; i < L * dh; i += blockDim.x) {
        int e = (int)(((float)i + 0.5f) * rl), t = i - e * L;
        float k = K[t * dh + e], gt = Gs[t * dh + e];
        out[i] = seg[t] == seg[last] ? __expf(Gs[last * dh + e] - gt) * k : 0.0f;
    }
}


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

// `i / n` for `i < 2^20`, from `rcp = 1 / n` (n <= 2^10).
__device__ __forceinline__ int kron_div(int i, float rcp) { return (int)(((float)i + 0.5f) * rcp); }

// The scans split a head's state into tiles over a cluster of blocks where the
// device has clusters (sm_90 on), else run it in one block (`KronOwn`). The steps'
// sums over all tiles are the one exchange between them per chunk.
//
// A chunk's ticket rises to KRON_TICKETS once every block of its cluster is done
// with it (`kron_ticket`), whatever the cluster's size.
#define KRON_TICKETS 8
// Entries of a block's key planes (`[L, R]`) a thread stages, for R up to 64.
#define KRON_NP 16

// Columns of a cluster scan's column group (`kron_own`), a multiple of 4.
__device__ __forceinline__ int kron_cols(int dh, int cg) { return ((dh + cg - 1) / cg + 3) & ~3; }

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

#if MMA_TF32
// A scan and the per-chunk kernel after it overlap as a programmatic dependent
// launch (`pdl.rs`): the scan lets its dependent start at once, raises chunk i's
// ticket in `ready` from each cluster block once the chunk's outputs are written,
// and the dependent's block for chunk i waits for it to reach KRON_TICKETS. One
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
__device__ __forceinline__ void kron_signal(unsigned* ready, int i, unsigned n) {
    if (ready && threadIdx.x == blockDim.x - 1) {
        __threadfence();
        atomicAdd(ready + i, n);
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

#if MMA_TF32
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
#endif

__device__ __forceinline__ void kron_f4(float* r, float4 x) {
    r[0] = x.x, r[1] = x.y, r[2] = x.z, r[3] = x.w;
}

__device__ __forceinline__ float4 kron_4f(const float* r) { return make_float4(r[0], r[1], r[2], r[3]); }

// The column slot j of thread tx holds: four-column runs at 64 q + 4 tx for the first
// 4 (NJ / 4) slots, then tx + 16 r, so a row's slots load in NJ / 4 + NJ % 4 reads.
template <int NJ>
__device__ __forceinline__ int kron_col(int j, int tx) {
    constexpr int NQ = NJ / 4;
    return j < 4 * NQ ? 64 * (j >> 2) + 4 * tx + (j & 3) : 64 * NQ + 16 * (j - 4 * NQ) + tx;
}

// Thread tx's slots of a staged row.
template <int NJ>
__device__ __forceinline__ void kron_row_ld(float* m, const float* row, int tx) {
    constexpr int NQ = NJ / 4;
#pragma unroll
    for (int q = 0; q < NQ; q++) kron_f4(m + 4 * q, *(const float4*)(row + 64 * q + 4 * tx));
#pragma unroll
    for (int r = 0; r < NJ - 4 * NQ; r++) m[4 * NQ + r] = row[64 * NQ + 16 * r + tx];
}

// Component s of a.
__device__ __forceinline__ float kron_lane4(float4 a, int s) {
    return s == 0 ? a.x : s == 1 ? a.y : s == 2 ? a.z : a.w;
}

#if MMA_TF32
// Asynchronous copies of `rows` rows of `cols` floats from `src` (row stride ss) to
// shared `dst` (row stride ds) by the block, four floats to a copy with `vec` (the
// strides and `cols` multiples of four).
__device__ __forceinline__ void kron_copy_rows(float* dst, int ds, const float* src, int ss, int rows,
                                               int cols, bool vec) {
    int u = vec ? 4 : 1, w = cols / u;
    float rw = 1.0f / max(w, 1);
    for (int q = threadIdx.x; q < rows * w; q += blockDim.x) {
        int r = kron_div(q, rw), c = u * (q - r * w);
        if (vec) cp_async16(dst + r * ds + c, src + (long long)r * ss + c, 16);
        else cp_async4(dst + r * ds + c, src + (long long)r * ss + c, 4);
    }
}
#endif

// Zeroes the first n floats of shared memory. Ends with a barrier.
__device__ __forceinline__ void kron_zero_smem(float* sm, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) sm[i] = 0.0f;
    __syncthreads();
}

#if MMA_TF32 && __CUDA_ARCH__ >= 900
// The state tile a cluster block owns: rows [e0, e0 + R) and columns [v0, v0 + W)
// of its head. A cluster's `cl` blocks are cl / cg row groups of RB rows by cg
// column groups of CB columns (both multiples of 4, RB at most 64); blocks past the
// head's edge own nothing. Every block carves its shared memory from the group
// sizes, so the exchange buffers sit at one offset in all of them.
//
// Thread (ty, tx) = (tid / 16, tid % 16) of a block works on rows (or steps)
// 4 ty + i and the columns `kron_col` gives its NJ = ceil(CB / 16) slots: staged
// rows have the stride ms = 16 NJ + 4, so the two row groups of a warp fall in
// distinct banks; for
// the same reason rows-major key planes have the stride rs (RB, or RB + 4 when that
// is a multiple of 8) and dims-major ones KRON_DP.
struct KronOwn {
    int e0, R, v0, W, RB, CB, ms, rs;
};

// Row stride of a dims-major key plane: 64 steps and a pad.
#define KRON_DP 68

__device__ __forceinline__ KronOwn kron_own(int rank, int cl, int dh, int cg) {
    KronOwn o;
    int rg = cl / cg, rr = rank / cg, cc = rank - rr * cg;
    o.RB = ((dh + rg - 1) / rg + 3) & ~3;
    o.CB = kron_cols(dh, cg);
    o.e0 = min(rr * o.RB, dh);
    o.R = min(o.RB, dh - o.e0);
    o.v0 = min(cc * o.CB, dh);
    o.W = min(o.CB, dh - o.v0);
    o.ms = 16 * ((o.CB + 15) >> 4) + 4;
    o.rs = o.RB + (o.RB & 7 ? 0 : 4);
    return o;
}

// Copies the block's tile between `M` (shared, `[·, ms]`) and its place in a head's
// `[dh, dh]` state `S` (global, nullable for zeros on the way in).
__device__ __forceinline__ void kron_tile_io(float* M, float* S, const KronOwn& o, int dh,
                                             bool in) {
    int tid = threadIdx.x;
    if (((dh | o.e0 | o.v0 | o.W) & 3) == 0) {
        int w4 = o.W >> 2, n = o.R * w4;
        float rw = 1.0f / max(w4, 1);
        for (int q = tid; q < n; q += blockDim.x) {
            int e = kron_div(q, rw), c = 4 * (q - e * w4);
            float4* m = (float4*)(M + e * o.ms + c);
            float4* s = (float4*)(S + (long long)(o.e0 + e) * dh + o.v0 + c);
            if (in) *m = S ? *s : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            else *s = *m;
        }
    } else {
        int n = o.R * o.W;
        float rw = 1.0f / max(o.W, 1);
        for (int q = tid; q < n; q += blockDim.x) {
            int e = kron_div(q, rw), c = q - e * o.W;
            float* m = M + e * o.ms + c;
            float* s = S + (long long)(o.e0 + e) * dh + o.v0 + c;
            if (in) *m = S ? *s : 0.0f;
            else *s = *m;
        }
    }
}

// What a cluster scan block reads of one chunk, loaded into registers a chunk ahead
// and stored to shared memory once the current chunk is done: its columns of the
// chunk's v rows (and dout rows, backward), the inverse, its rows of the decayed
// planes of `kron_pack` (E1 γ ⊙ k, E2 γ_L/γ ⊙ k, and backward E3 γ ⊙ q) and of the
// chunk's last G row, the reset flags, the gate logits (and dul). Four floats to a
// load where the shapes allow (`kron_vec`), else one.
template <int NE, bool BWD>
struct KronAhead {
    float v[4 * NE], dd[BWD ? 4 * NE : 1], ts[16], e1[KRON_NP], e2[KRON_NP],
        e3[BWD ? KRON_NP : 1];
    float bb, bcv, du, gl, fl;
};

// The halves of a `KronAhead` the backward cluster scan loads and stores apart: what
// the chunk's solve reads, and what its state update reads (dout rows, E1, E3). The
// forward moves both at once.
#define KRON_SOLVE 1
#define KRON_UPDATE 2
#define KRON_WHOLE 3

// Shared copies of one chunk's `KronAhead`: v (and dout) rows `[64, ms]`, the
// inverse `[Lc, Lc]`, the bilinear's plane (E1 forward, E2 backward) dims-major
// `[RB, KRON_DP]`, the update's (E2 forward, E1 and E3 backward) `[64, rs]`, exp of
// the last G row, σ of the gate logits, dul.
struct KronStage {
    float *Vs, *Ds, *Ts, *E1, *E2, *E3, *gl, *sb, *sc, *du;
};


// Whether a chunk of L steps stages four floats at a time for the tile `o`.
__device__ __forceinline__ bool kron_vec(const KronOwn& o, int dh, int L) {
    return ((dh | L | o.e0 | o.v0 | o.R | o.W) & 3) == 0;
}

// Loads `PART` of chunk c's `KronAhead` for the tile `o`. Every load is
// unconditional, from an address clamped into the chunk and the head: what lies past
// the tile is never stored, and no select waits on a load before the next chunk.
template <int NE, bool BWD, int PART = KRON_WHOLE>
__device__ __forceinline__ void kron_ahead_load(KronAhead<NE, BWD>& a, const float* __restrict__ pk,
                                                const float* __restrict__ epk,
                                                const float* __restrict__ g,
                                                const float* __restrict__ bc,
                                                const float* __restrict__ tinv,
                                                const float* __restrict__ dytil,
                                                const float* __restrict__ dul, int bh, int b,
                                                int h, int c, int B, int T, int H, int dh, int C,
                                                const KronOwn& o) {
    constexpr bool SO = PART & KRON_SOLVE, UP = PART & KRON_UPDATE;
    int tid = threadIdx.x, BH = B * H, d = H * dh, nc = (T + C - 1) / C, Lc = min(C, T);
    int t0 = c * C, L = min(C, T - t0);
    long long n0 = (long long)b * T + t0;
    bool vec = kron_vec(o, dh, L);
    int u4 = vec ? 4 : 1, R = max(o.R, u4), W = max(o.W, u4);
    int e0 = min(o.e0, dh - u4), v0 = min(o.v0, dh - u4);
    const float* V = pk + kron_pk(2, BH, bh, T, t0, dh);
    const float* G = pk + kron_pk(3, BH, bh, T, t0, dh);
    const float* E1 = epk + kron_pk(0, BH, bh, T, t0, dh);
    const float* E2 = epk + kron_pk(1, BH, bh, T, t0, dh);
    const float* E3 = epk + kron_pk(2, BH, bh, T, t0, dh);
    const float* ti = tinv + ((long long)bh * nc + c) * Lc * Lc;
    const float* dy = dytil + n0 * d + h * dh;
    if (vec) {
        int w4 = W >> 2, r4 = R >> 2, l4 = L >> 2, nv = L * w4 - 1, np = L * r4 - 1;
        float rw = 1.0f / w4, rr = 1.0f / r4, rl = 1.0f / l4;
#pragma unroll
        for (int k = 0; k < NE; k++) {
            int q = min(tid + 256 * k, nv), t = kron_div(q, rw), col = v0 + 4 * (q - t * w4);
            if constexpr (SO) kron_f4(a.v + 4 * k, *(const float4*)(V + t * dh + col));
            if constexpr (BWD && UP) kron_f4(a.dd + 4 * k, *(const float4*)(dy + (long long)t * d + col));
        }
#pragma unroll
        for (int k = 0; k < KRON_NP / 4; k++) {
            int q = min(tid + 256 * k, np);
            int tr = kron_div(q, rr), er = 4 * (q - tr * r4), ec = kron_div(q, rl), tc = 4 * (q - ec * l4);
            int iar = tr * dh + e0 + er, iac = (e0 + ec) * L + tc;
            if constexpr (BWD ? UP : SO)
                kron_f4(a.e1 + 4 * k, *(const float4*)(E1 + (BWD ? iar : iac)));
            if constexpr (SO) kron_f4(a.e2 + 4 * k, *(const float4*)(E2 + (BWD ? iac : iar)));
            if constexpr (BWD && UP) kron_f4(a.e3 + 4 * k, *(const float4*)(E3 + iar));
        }
    } else {
        int nv = L * W - 1, np = L * R - 1;
        float rw = 1.0f / W, rr = 1.0f / R, rl = 1.0f / L;
#pragma unroll
        for (int k = 0; k < 4 * NE; k++) {
            int i = min(tid + 256 * k, nv), t = kron_div(i, rw), col = v0 + i - t * W;
            if constexpr (SO) a.v[k] = V[t * dh + col];
            if constexpr (BWD && UP) a.dd[k] = dy[(long long)t * d + col];
        }
#pragma unroll
        for (int k = 0; k < KRON_NP; k++) {
            int i = min(tid + 256 * k, np);
            int tr = kron_div(i, rr), er = i - tr * R, ec = kron_div(i, rl), tc = i - ec * L;
            int iar = tr * dh + e0 + er, iac = (e0 + ec) * L + tc;
            if constexpr (BWD ? UP : SO) a.e1[k] = E1[BWD ? iar : iac];
            if constexpr (SO) a.e2[k] = E2[BWD ? iac : iar];
            if constexpr (BWD && UP) a.e3[k] = E3[iar];
        }
    }
    if constexpr (!SO) return;
    if ((Lc & 3) == 0) {
        int nt = L * Lc / 4 - 1;
#pragma unroll
        for (int k = 0; k < 4; k++) kron_f4(a.ts + 4 * k, ((const float4*)ti)[min(tid + 256 * k, nt)]);
    } else {
        int nt = L * Lc - 1;
#pragma unroll
        for (int k = 0; k < 16; k++) a.ts[k] = ti[min(tid + 256 * k, nt)];
    }
    int tg = min(tid, R - 1), tl = min(tid, L - 1);
    long long n = n0 + tl;
    a.gl = G[(L - 1) * dh + e0 + tg];
    a.fl = g[n * d];
    a.bb = bc[n * 2 * H + h];
    a.bcv = BWD ? 0.0f : bc[n * 2 * H + H + h];
    a.du = BWD ? dul[(long long)bh * T + t0 + tl] : 0.0f;
}

// Stores `PART` of a chunk's `KronAhead` (see `KronStage`). With the solve's half it
// returns whether no row of the chunk starts a document. Ends with a barrier.
template <int NE, bool BWD, int PART = KRON_WHOLE>
__device__ __forceinline__ bool kron_ahead_store(const KronAhead<NE, BWD>& a, const KronStage& st,
                                                 int L, int Lc, int dh, const KronOwn& o) {
    constexpr bool SO = PART & KRON_SOLVE, UP = PART & KRON_UPDATE;
    int tid = threadIdx.x, R = o.R, W = o.W, ms = o.ms, rs = o.rs;
    float* rp = BWD ? st.E1 : st.E2;
    float* cp = BWD ? st.E2 : st.E1;
    if (kron_vec(o, dh, L)) {
        int w4 = W >> 2, r4 = R >> 2, l4 = L >> 2;
        float rw = 1.0f / max(w4, 1), rr = 1.0f / max(r4, 1), rl = 1.0f / l4;
#pragma unroll
        for (int k = 0; k < NE; k++) {
            int q = tid + 256 * k;
            if (q >= L * w4) continue;
            int t = kron_div(q, rw), at = t * ms + 4 * (q - t * w4);
            if constexpr (SO) *(float4*)(st.Vs + at) = kron_4f(a.v + 4 * k);
            if constexpr (BWD && UP) *(float4*)(st.Ds + at) = kron_4f(a.dd + 4 * k);
        }
#pragma unroll
        for (int k = 0; k < KRON_NP / 4; k++) {
            int q = tid + 256 * k;
            if (q >= L * r4) continue;
            int tr = kron_div(q, rr), ec = kron_div(q, rl);
            int ar = tr * rs + 4 * (q - tr * r4), ac = ec * KRON_DP + 4 * (q - ec * l4);
            if constexpr (BWD ? UP : SO) *(float4*)(rp + ar) = kron_4f(BWD ? a.e1 + 4 * k : a.e2 + 4 * k);
            if constexpr (SO) *(float4*)(cp + ac) = kron_4f(BWD ? a.e2 + 4 * k : a.e1 + 4 * k);
            if constexpr (BWD && UP) *(float4*)(st.E3 + ar) = kron_4f(a.e3 + 4 * k);
        }
    } else {
        float rw = 1.0f / max(W, 1), rr = 1.0f / max(R, 1), rl = 1.0f / L;
#pragma unroll
        for (int k = 0; k < 4 * NE; k++) {
            int i = tid + 256 * k;
            if (i >= L * W) continue;
            int t = kron_div(i, rw), at = t * ms + i - t * W;
            if constexpr (SO) st.Vs[at] = a.v[k];
            if constexpr (BWD && UP) st.Ds[at] = a.dd[k];
        }
#pragma unroll
        for (int k = 0; k < KRON_NP; k++) {
            int i = tid + 256 * k;
            if (i >= L * R) continue;
            int tr = kron_div(i, rr), ec = kron_div(i, rl);
            int ar = tr * rs + i - tr * R, ac = ec * KRON_DP + i - ec * L;
            if constexpr (BWD ? UP : SO) rp[ar] = BWD ? a.e1[k] : a.e2[k];
            if constexpr (SO) cp[ac] = BWD ? a.e2[k] : a.e1[k];
            if constexpr (BWD && UP) st.E3[ar] = a.e3[k];
        }
    }
    if constexpr (SO) {
        if ((Lc & 3) == 0) {
#pragma unroll
            for (int k = 0; k < 4; k++) {
                int q = tid + 256 * k;
                if (q < L * Lc / 4) ((float4*)st.Ts)[q] = kron_4f(a.ts + 4 * k);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 16; k++) {
                int i = tid + 256 * k;
                if (i < L * Lc) st.Ts[i] = a.ts[k];
            }
        }
        if (tid < R) st.gl[tid] = __expf(a.gl);
        if (tid < L) {
            st.sb[tid] = kron_sigmoid(a.bb);
            if constexpr (!BWD) st.sc[tid] = kron_sigmoid(a.bcv);
            else st.du[tid] = a.du;
        }
    }
    return !__syncthreads_or(SO && tid < L && a.fl <= KRON_RESET);
}

// The step sums of a chunk over the cluster's `cl` blocks into `out[t]`, t < L, and
// 0 past it; `part` is this block's. Ends with a barrier.
__device__ __forceinline__ void kron_cluster_reduce(const float* part, float* out, int L, int cl) {
    kron_cluster_sync();
    int t = threadIdx.x;
    if (t < 64) {
        float x = 0.0f;
        if (t < L)
            for (int r = 0; r < cl; r++) x += kron_ld_cluster(part + t, r);
        out[t] = x;
    }
    __syncthreads();
}


// A cluster block's state tile in registers: rows 4 ty + i, columns `kron_col`.
template <int NJ>
struct KronAcc {
    float c[4][NJ];
};


// `x[t, v] = Σ_{e<R} A[e, t] M[e, v]` for the 64 step rows, A the rows-major plane
// `[64, rs]` (ROWS) or the dims-major `[RB, KRON_DP]`, M the tile `[RB, ms]`, which
// is zero past its rows.
template <int NJ, bool ROWS>
__device__ __forceinline__ void kron_bilinear_left(KronAcc<NJ>& x, const float* A, const float* M,
                                                   const KronOwn& o) {
    int ty = threadIdx.x >> 4, tx = threadIdx.x & 15, ms = o.ms;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) x.c[i][j] = 0.0f;
    if constexpr (ROWS) {
        const float* ap = A + 4 * ty * o.rs;
#pragma unroll 4
        for (int e = 0; e < o.R; e += 4) {
            float4 a[4];
#pragma unroll
            for (int i = 0; i < 4; i++) a[i] = *(const float4*)(ap + i * o.rs + e);
#pragma unroll
            for (int s = 0; s < 4; s++) {
                float m[NJ];
                kron_row_ld<NJ>(m, M + (e + s) * ms, tx);
#pragma unroll
                for (int i = 0; i < 4; i++)
#pragma unroll
                    for (int j = 0; j < NJ; j++) x.c[i][j] += kron_lane4(a[i], s) * m[j];
            }
        }
    } else {
        const float* ap = A + 4 * ty;
#pragma unroll 4
        for (int e = 0; e < o.R; e++) {
            float4 a = *(const float4*)(ap + e * KRON_DP);
            float m[NJ];
            kron_row_ld<NJ>(m, M + e * ms, tx);
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                x.c[0][j] += a.x * m[j];
                x.c[1][j] += a.y * m[j];
                x.c[2][j] += a.z * m[j];
                x.c[3][j] += a.w * m[j];
            }
        }
    }
}

// `part[t] = Σ_v x[t, v] w[t, v]`, w the v rows `[64, ms]`, zero past the tile's
// columns: each step's sum is whole within the block.
template <int NJ>
__device__ __forceinline__ void kron_bilinear_right(const KronAcc<NJ>& x, const float* w,
                                                    const KronOwn& o, float* part) {
    int ty = threadIdx.x >> 4, tx = threadIdx.x & 15, ms = o.ms;
    float p[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float m[NJ];
        kron_row_ld<NJ>(m, w + (4 * ty + i) * ms, tx);
        p[i] = 0.0f;
#pragma unroll
        for (int j = 0; j < NJ; j++) p[i] += x.c[i][j] * m[j];
    }
    // The four sums over the 16 lanes of tx, two of them after the first exchange,
    // one after the second: lane tx ends with step 4 ty + (tx >> 2) & 3.
    bool h8 = tx & 8, h4 = tx & 4;
    float k0 = (h8 ? p[2] : p[0]) + __shfl_xor_sync(0xffffffffu, h8 ? p[0] : p[2], 8);
    float k1 = (h8 ? p[3] : p[1]) + __shfl_xor_sync(0xffffffffu, h8 ? p[1] : p[3], 8);
    float k = (h4 ? k1 : k0) + __shfl_xor_sync(0xffffffffu, h4 ? k0 : k1, 4);
    k = kron_quad_sum(k);
    if ((tx & 3) == 0) part[4 * ty + (tx >> 2)] = k;
}

template <int NJ>
__device__ __forceinline__ void kron_acc_load(KronAcc<NJ>& q, const float* M, const KronOwn& o) {
    int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
            q.c[i][j] = 4 * ty < o.RB ? M[(4 * ty + i) * o.ms + kron_col<NJ>(j, tx)] : 0.0f;
}

// Stores the tile into `M`, keeping zeros (in both) past its rows and columns: there
// the backward's update reads what its shared region held before.
template <int NJ>
__device__ __forceinline__ void kron_acc_store(KronAcc<NJ>& q, float* M, const KronOwn& o) {
    int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
    if (4 * ty >= o.RB) return;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) {
            int v = kron_col<NJ>(j, tx);
            q.c[i][j] = 4 * ty + i < o.R && v < o.W ? q.c[i][j] : 0.0f;
            M[(4 * ty + i) * o.ms + v] = q.c[i][j];
        }
}

// `q = diag(γ_L) q + Σ_{t<L} kx1[t, :]ᵀ w1[t, :]` (+ the same for kx2, w2 with TWO):
// kx `[64, rs]`, w `[64, ms]`; γ_L is `gl` (exp'd) where `keep`, else 0.
template <int NJ, bool TWO>
__device__ __forceinline__ void kron_acc_update(KronAcc<NJ>& q, const float* gl, bool keep,
                                                const float* kx1, const float* w1,
                                                const float* kx2, const float* w2, int L,
                                                const KronOwn& o) {
    int ty = threadIdx.x >> 4, tx = threadIdx.x & 15, ms = o.ms, rs = o.rs;
    if (4 * ty >= o.RB) return;
    float4 f = keep ? *(const float4*)(gl + 4 * ty) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < NJ; j++) q.c[0][j] *= f.x, q.c[1][j] *= f.y, q.c[2][j] *= f.z, q.c[3][j] *= f.w;
#pragma unroll
    for (int pass = 0; pass < (TWO ? 2 : 1); pass++) {
        const float* ap = (pass ? kx2 : kx1) + 4 * ty;
#pragma unroll 4
        for (int t = 0; t < L; t++) {
            float4 a = *(const float4*)(ap + t * rs);
            float m[NJ];
            kron_row_ld<NJ>(m, (pass ? w2 : w1) + t * ms, tx);
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                q.c[0][j] += a.x * m[j];
                q.c[1][j] += a.y * m[j];
                q.c[2][j] += a.z * m[j];
                q.c[3][j] += a.w * m[j];
            }
        }
    }
}

// `q = diag(γ_L) q + Σ_{t<L} kx[t, :]ᵀ w[t, :]` with kx the dims-major plane
// `[RB, KRON_DP]`, w `[64, ms]` zero from row L to the next multiple of 4.
template <int NJ>
__device__ __forceinline__ void kron_acc_update_dims(KronAcc<NJ>& q, const float* gl, bool keep,
                                                     const float* kx, const float* w, int L,
                                                     const KronOwn& o) {
    int ty = threadIdx.x >> 4, tx = threadIdx.x & 15, ms = o.ms;
    if (4 * ty >= o.RB) return;
    float4 f = keep ? *(const float4*)(gl + 4 * ty) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < NJ; j++) q.c[0][j] *= f.x, q.c[1][j] *= f.y, q.c[2][j] *= f.z, q.c[3][j] *= f.w;
    const float* ap = kx + 4 * ty * KRON_DP;
#pragma unroll 4
    for (int t = 0; t < L; t += 4) {
        float4 a[4];
#pragma unroll
        for (int i = 0; i < 4; i++) a[i] = *(const float4*)(ap + i * KRON_DP + t);
#pragma unroll
        for (int s = 0; s < 4; s++) {
            float m[NJ];
            kron_row_ld<NJ>(m, w + (t + s) * ms, tx);
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < NJ; j++) q.c[i][j] += kron_lane4(a[i], s) * m[j];
        }
    }
}



// Carves a cluster scan's shared memory: the tile `[RB, ms]`, the exchange buffers
// (two, alternating by chunk), two step vectors, a `[4, 64]` scratch, the v rows,
// exp of the last G row `[RB]`, then the staged chunk. The forward stages Ts, its E1
// rows `[64, rs]`, its dims-major E2 and σ of both gate logits; the backward one
// region its chunk's halves take in turn: Ts, the dims-major E2, σ(β) and dul while
// it solves, the dout rows and the E3 and E1 rows while it updates. `ClusterTile` in
// kron/cluster.rs repeats the sum. Returns the floats carved.
__device__ __forceinline__ int kron_cluster_smem(float* sm, const KronOwn& o, int Lc, bool bwd,
                                                 KronStage& st, float** M, float** part,
                                                 float** s1, float** s2, float** red) {
    int ts = (Lc * Lc + 3) & ~3;
    *M = sm;
    *part = *M + o.RB * o.ms;
    *s1 = *part + 128;
    *s2 = *s1 + 64;
    *red = *s2 + 64;
    st.Vs = *red + 256;
    st.gl = st.Vs + 64 * o.ms;
    float* f = st.gl + o.RB;
    if (!bwd) {
        st.Ts = f;
        st.E1 = st.Ts + ts;
        st.E2 = st.E1 + 64 * o.rs;
        st.sb = st.E2 + o.RB * KRON_DP;
        st.sc = st.sb + 64;
        st.du = nullptr, st.Ds = nullptr, st.E3 = nullptr;
        return (int)(st.sc + 64 - sm);
    }
    st.Ts = f;
    st.E2 = st.Ts + ts;
    st.sb = st.E2 + o.RB * KRON_DP;
    st.du = st.sb + 64;
    st.sc = nullptr;
    st.Ds = f;
    st.E3 = st.Ds + 64 * o.ms;
    st.E1 = st.E3 + 64 * o.rs;
    int solve = ts + o.RB * KRON_DP + 128, update = 64 * o.ms + 128 * o.rs;
    return (int)(f - sm) + max(solve, update);
}

// Ticket raise of a cluster block for its chunk: KRON_TICKETS over the cluster.
__device__ __forceinline__ unsigned kron_ticket(int rank, int cl) {
    return rank == 0 ? KRON_TICKETS + 1 - cl : 1;
}

// The scalars of a chunk a forward cluster scan block loads a chunk ahead: its row
// of the chunk's last G row, the reset flag, both gate logits of its step.
struct KronFwdNext {
    float gl, fl, bb, bcv;
};

__device__ __forceinline__ void kron_fwd_next_load(KronFwdNext& a, const float* __restrict__ pk,
                                                   const float* __restrict__ g,
                                                   const float* __restrict__ bc, int bh, int b,
                                                   int h, int c, int B, int T, int H, int dh,
                                                   int C, const KronOwn& o) {
    int tid = threadIdx.x, t0 = c * C, L = min(C, T - t0), tl = min(tid, L - 1);
    long long n = (long long)b * T + t0 + tl;
    a.gl = pk[kron_pk(3, B * H, bh, T, t0, dh) + (L - 1) * dh + min(o.e0 + tid, dh - 1)];
    a.fl = g[n * H * dh];
    a.bb = bc[n * 2 * H + h];
    a.bcv = bc[n * 2 * H + H + h];
}

// Stores a chunk's `KronFwdNext` (exp of the G row, σ of the logits) once the
// `cp.async` groups but the latest N have landed. Returns whether no row of the
// chunk starts a document. Ends with a barrier.
template <int N>
__device__ __forceinline__ bool kron_fwd_next_store(const KronFwdNext& a, const KronStage& st, int L,
                                                    const KronOwn& o) {
    int tid = threadIdx.x;
    if (tid < o.R) st.gl[tid] = __expf(a.gl);
    if (tid < L) {
        st.sb[tid] = kron_sigmoid(a.bb);
        st.sc[tid] = kron_sigmoid(a.bcv);
    }
    cp_async_wait<N>();
    return !__syncthreads_or(tid < L && a.fl <= KRON_RESET);
}

// The chunk's planes a forward cluster scan block copies into shared memory: its E1
// columns, its E2 rows (dims-major), the inverse and its v columns, each into a
// buffer the chunk before has done with, as one `cp.async` group.
#define KRON_CP_E1 1
#define KRON_CP_TS 2
#define KRON_CP_E2V 4

template <int PART>
__device__ __forceinline__ void kron_fwd_copy(const KronStage& st, const float* __restrict__ pk,
                                              const float* __restrict__ epk,
                                              const float* __restrict__ tinv, int bh, int c, int B,
                                              int T, int H, int dh, int C, const KronOwn& o) {
    int BH = B * H, nc = (T + C - 1) / C, Lc = min(C, T), t0 = c * C, L = min(C, T - t0);
    bool v4 = (dh & 3) == 0;
    if constexpr (PART & KRON_CP_E1)
        kron_copy_rows(st.E1, o.rs, epk + kron_pk(0, BH, bh, T, t0, dh) + o.e0, dh, L, o.R, v4);
    if constexpr (PART & KRON_CP_TS)
        kron_copy_rows(st.Ts, Lc, tinv + ((long long)bh * nc + c) * Lc * Lc, Lc, Lc, Lc, (Lc & 3) == 0);
    if constexpr (PART & KRON_CP_E2V) {
        kron_copy_rows(st.E2, KRON_DP, epk + kron_pk(1, BH, bh, T, t0, dh) + o.e0 * L, L, o.R, L,
                       v4 && (L & 3) == 0);
        kron_copy_rows(st.Vs, o.ms, pk + kron_pk(2, BH, bh, T, t0, dh) + o.v0, dh, L, o.W, v4);
    }
    cp_async_commit();
}

// `kron_scan_fwd` over a cluster of `cl` blocks per (b, h), each owning a tile of
// the state (`KronOwn`). The next chunk's planes land by `cp.async` while the
// current one runs (`kron_fwd_copy`). Grid (B·H·cl), launched with clusters of cl.
template <int NJ>
__device__ void kron_scan_fwd_cl_t(const float* __restrict__ pk, const float* __restrict__ epk,
                                   const float* __restrict__ g,
                                   const float* __restrict__ bc, const float* __restrict__ tinv,
                                   const float* s0, float* states, float* s_final,
                                   float* __restrict__ u, float* __restrict__ p,
                                   unsigned* ready, int cl, int cg, int B, int T, int H, int dh,
                                   int C) {
    extern __shared__ __align__(16) float sm[];
    kron_pdl_trigger();
    int rank = kron_cluster_rank();
    int bh = blockIdx.x / cl, b = bh / H, h = bh - b * H;
    int nc = (T + C - 1) / C, Lc = min(C, T), tid = threadIdx.x;
    KronOwn o = kron_own(rank, cl, dh, cg);
    long long sz = (long long)dh * dh;
    KronStage st;
    float *S, *part, *sr, *y, *red;
    int n = kron_cluster_smem(sm, o, Lc, false, st, &S, &part, &sr, &y, &red);
    kron_zero_smem(sm, n);
    KronFwdNext nx;
    KronAcc<NJ> acc, bl;

    kron_tile_io(S, s0 ? (float*)s0 + bh * sz : nullptr, o, dh, true);
    kron_fwd_copy<KRON_CP_E1 | KRON_CP_TS | KRON_CP_E2V>(st, pk, epk, tinv, bh, 0, B, T, H, dh, C, o);
    kron_fwd_next_load(nx, pk, g, bc, bh, b, h, 0, B, T, H, dh, C, o);
    bool keep = kron_fwd_next_store<0>(nx, st, Lc, o);
    kron_acc_load<NJ>(acc, S, o);
    for (int c = 0; c < nc; c++) {
        int t0 = c * C, L = min(C, T - t0);
        bool more = c + 1 < nc;
        if (c > 0 && states) kron_tile_io(S, states + ((long long)bh * (nc - 1) + c - 1) * sz, o, dh, false);
        if (more) kron_fwd_next_load(nx, pk, g, bc, bh, b, h, c + 1, B, T, H, dh, C, o);

        // p_t = (γ_t ⊙ k_t)ᵀ S0 v_t, and y = σ(c) - σ(β) ⊙ p
        float* pc = part + (c & 1) * 64;
        kron_bilinear_left<NJ, true>(bl, st.E1, S, o);
        cp_async_wait<0>();
        __syncthreads();
        kron_bilinear_right<NJ>(bl, st.Vs, o, pc);
        kron_cluster_reduce(pc, sr, L, cl);
        if (more) kron_fwd_copy<KRON_CP_E1>(st, pk, epk, tinv, bh, c + 1, B, T, H, dh, C, o);
        if (tid < 64) {
            float pv = sr[tid];
            if (rank == 0 && tid < L) p[(long long)bh * T + t0 + tid] = pv;
            y[tid] = tid < L ? st.sc[tid] - st.sb[tid] * pv : 0.0f;
        }
        __syncthreads();
        // u = Tinv y, and the v rows scaled by it (0 past L)
        {
            int t = tid >> 2, q4 = tid & 3;
            float x = 0.0f;
            if ((Lc & 3) == 0) {
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    int j = 4 * (q4 + 4 * k);
                    if (j < Lc && t < Lc) {
                        float4 a = *(const float4*)(st.Ts + t * Lc + j), z = *(const float4*)(y + j);
                        x += a.x * z.x + a.y * z.y + a.z * z.z + a.w * z.w;
                    }
                }
            } else if (t < Lc) {
                for (int j = q4; j < Lc; j += 4) x += st.Ts[t * Lc + j] * y[j];
            }
            x = kron_quad_sum(x);
            if (rank == 0 && q4 == 0 && t < L) u[(long long)bh * T + t0 + t] = x;
            x = t < L ? x : 0.0f;
            for (int v = 4 * q4; v < o.ms; v += 16) {
                float4* r = (float4*)(st.Vs + t * o.ms + v);
                float4 a = *r;
                *r = make_float4(a.x * x, a.y * x, a.z * x, a.w * x);
            }
        }
        __syncthreads();
        if (more) kron_fwd_copy<KRON_CP_TS>(st, pk, epk, tinv, bh, c + 1, B, T, H, dh, C, o);
        kron_signal(ready, bh * nc + c, kron_ticket(rank, cl));

        // S <- diag(γ_L) S + Σ_t (γ_L/γ_t ⊙ k_t)(u_t v_t)ᵀ
        kron_acc_update_dims<NJ>(acc, st.gl, keep, st.E2, st.Vs, L, o);
        __syncthreads();
        if (more) kron_fwd_copy<KRON_CP_E2V>(st, pk, epk, tinv, bh, c + 1, B, T, H, dh, C, o);
        kron_acc_store<NJ>(acc, S, o);
        if (more) keep = kron_fwd_next_store<2>(nx, st, min(C, T - t0 - C), o);
        else __syncthreads();
    }
    if (s_final) kron_tile_io(S, s_final + bh * sz, o, dh, false);
    kron_cluster_sync();
}

// By ceil(CB / 16), the width of a column group.
extern "C" __global__ void __launch_bounds__(256)
    kron_scan_fwd_cl(const float* __restrict__ pk, const float* __restrict__ epk,
                     const float* __restrict__ g,
                     const float* __restrict__ bc, const float* __restrict__ tinv,
                     const float* s0, float* states, float* s_final, float* __restrict__ u,
                     float* __restrict__ p, unsigned* ready, int cl, int cg, int B, int T, int H,
                     int dh, int C) {
#define KRON_SCAN_FWD(n)                                                                     \
    case n:                                                                                  \
        kron_scan_fwd_cl_t<n>(pk, epk, g, bc, tinv, s0, states, s_final, u, p, ready, cl, cg, B, T, \
                              H, dh, C);                                                     \
        break;
    switch ((kron_cols(dh, cg) + 15) / 16) {
        KRON_SCAN_FWD(1) KRON_SCAN_FWD(2) KRON_SCAN_FWD(3) KRON_SCAN_FWD(4) KRON_SCAN_FWD(5)
        KRON_SCAN_FWD(6) KRON_SCAN_FWD(7) KRON_SCAN_FWD(8) KRON_SCAN_FWD(9) KRON_SCAN_FWD(10)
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
    kron_await(ready, bh * nc + c, KRON_TICKETS);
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
        KRON_CHUNK_OUT(9) KRON_CHUNK_OUT(10)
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
// `kron_scan_bwd` over a cluster of `cl` blocks per (b, h), each owning a tile of
// the state gradient (`KronOwn`). Grid (B·H·cl), launched with clusters of cl.
template <int NJ>
__device__ void kron_scan_bwd_cl_t(const float* __restrict__ pk, const float* __restrict__ epk,
                                   const float* __restrict__ g,
                                   const float* __restrict__ bc, const float* __restrict__ dul,
                                   const float* __restrict__ tinv,
                                   const float* __restrict__ dytil, const float* ds_in,
                                   float* ds0, float* dstates, float* __restrict__ dr,
                                   unsigned* ready, int cl, int cg, int B, int T, int H, int dh,
                                   int C) {
    extern __shared__ __align__(16) float sm[];
    kron_pdl_trigger();
    int rank = kron_cluster_rank();
    int bh = blockIdx.x / cl, b = bh / H, h = bh - b * H;
    int nc = (T + C - 1) / C, Lc = min(C, T), tid = threadIdx.x;
    KronOwn o = kron_own(rank, cl, dh, cg);
    long long sz = (long long)dh * dh;
    KronStage st;
    float *dS, *part, *sdu, *z, *red;
    int n = kron_cluster_smem(sm, o, Lc, true, st, &dS, &part, &sdu, &z, &red);
    kron_zero_smem(sm, n);
    KronAhead<NJ, true> ah;
    KronAcc<NJ> acc, bl;

    kron_tile_io(dS, ds_in ? (float*)ds_in + bh * sz : nullptr, o, dh, true);
    kron_ahead_load<NJ, true>(ah, pk, epk, g, bc, tinv, dytil, dul, bh, b, h, nc - 1, B, T, H, dh,
                              C, o);
    bool keep = kron_ahead_store<NJ, true, KRON_SOLVE>(ah, st, T - (nc - 1) * C, Lc, dh, o);
    kron_acc_load<NJ>(acc, dS, o);
    for (int c = nc - 1; c >= 0; c--) {
        int t0 = c * C, L = min(C, T - t0);
        if (c < nc - 1) kron_tile_io(dS, dstates + ((long long)bh * (nc - 1) + c) * sz, o, dh, false);
        if (c > 0)
            kron_ahead_load<NJ, true, KRON_SOLVE>(ah, pk, epk, g, bc, tinv, dytil, dul, bh, b, h,
                                                  c - 1, B, T, H, dh, C, o);

        // du_t = dul_t + (γ_L/γ_t ⊙ k_t)ᵀ dS v_t
        float* pc = part + (c & 1) * 64;
        kron_bilinear_left<NJ, false>(bl, st.E2, dS, o);
        kron_bilinear_right<NJ>(bl, st.Vs, o, pc);
        kron_cluster_reduce(pc, sdu, L, cl);
        if (tid < 64) z[tid] = tid < L ? sdu[tid] + st.du[tid] : 0.0f;
        __syncthreads();
        // dr = Tinvᵀ du in four parts of 16 steps, then the v rows scaled by
        // dp = -σ(β) ⊙ dr
        {
            int t = tid & 63, q = tid >> 6;
            float x = 0.0f;
            if (t < Lc)
#pragma unroll 4
                for (int s = 16 * q; s < min(16 * q + 16, Lc); s++) x += st.Ts[s * Lc + t] * z[s];
            red[tid] = x;
            __syncthreads();
            x = red[t] + red[64 + t] + red[128 + t] + red[192 + t];
            if (t < L) {
                if (rank == 0 && q == 0) dr[(long long)bh * T + t0 + t] = x;
                float dp = -st.sb[t] * x;
                for (int v = 4 * q; v < o.ms - 4; v += 16) {
                    float4* r = (float4*)(st.Vs + t * o.ms + v);
                    float4 a = *r;
                    *r = make_float4(a.x * dp, a.y * dp, a.z * dp, a.w * dp);
                }
            }
        }
        __syncthreads();
        kron_signal(ready, bh * nc + c, kron_ticket(rank, cl));
        if (c == 0 && !ds0) break;
        // The solve's half is read; the update's takes its place.
        kron_ahead_store<NJ, true, KRON_UPDATE>(ah, st, L, Lc, dh, o);
        if (c > 0)
            kron_ahead_load<NJ, true, KRON_UPDATE>(ah, pk, epk, g, bc, tinv, dytil, dul, bh, b, h,
                                                   c - 1, B, T, H, dh, C, o);

        // dS0 = diag(γ_L) dS + Σ_t γ_t ⊙ (q_t dout_tᵀ + dp_t k_t v_tᵀ)
        kron_acc_update<NJ, true>(acc, st.gl, keep, st.E3, st.Ds, st.E1, st.Vs, L, o);
        __syncthreads();
        kron_acc_store<NJ>(acc, dS, o);
        if (c > 0) keep = kron_ahead_store<NJ, true, KRON_SOLVE>(ah, st, C, Lc, dh, o);
        else __syncthreads();
    }
    if (ds0) kron_tile_io(dS, ds0 + bh * sz, o, dh, false);
    kron_cluster_sync();
}

// By ceil(CB / 16), the width of a column group.
extern "C" __global__ void __launch_bounds__(256)
    kron_scan_bwd_cl(const float* __restrict__ pk, const float* __restrict__ epk,
                     const float* __restrict__ g,
                     const float* __restrict__ bc, const float* __restrict__ dul,
                     const float* __restrict__ tinv, const float* __restrict__ dytil,
                     const float* ds_in, float* ds0, float* dstates, float* __restrict__ dr,
                     unsigned* ready, int cl, int cg, int B, int T, int H, int dh, int C) {
#define KRON_SCAN_BWD(n)                                                                        \
    case n:                                                                                     \
        kron_scan_bwd_cl_t<n>(pk, epk, g, bc, dul, tinv, dytil, ds_in, ds0, dstates, dr, ready, cl, cg, \
                              B, T, H, dh, C);                                                  \
        break;
    switch ((kron_cols(dh, cg) + 15) / 16) {
        KRON_SCAN_BWD(1) KRON_SCAN_BWD(2) KRON_SCAN_BWD(3) KRON_SCAN_BWD(4) KRON_SCAN_BWD(5)
        KRON_SCAN_BWD(6) KRON_SCAN_BWD(7) KRON_SCAN_BWD(8) KRON_SCAN_BWD(9) KRON_SCAN_BWD(10)
    }
#undef KRON_SCAN_BWD
}
#endif

#if MMA_TF32
// Dims of the state a slab of `kron_entry_prods` contracts.
#define KRON_EPV 32

// The products of a chunk's entry state S0 that `kron_bwd_post` reads, for steps t
// and key dims e: P0[t, e] = Σ_v dout_tv S0[e, v], P1 the same with v_t and
// P2[t, e] = Σ_v (γ ⊙ k)_tv S0[v, e], γ ⊙ k from the backward's `epk`, into
// `ep [3, B·H, T, dh]`, zeros where the chunk has no entry state. Grid (B·H, chunks,
// tiles of 16 NJ dims), 256 threads: thread (ty, tx) owns steps 4 ty + i and the
// columns `kron_col` of the tile. The state goes by slabs of KRON_EPV dims v,
// double-buffered: the three row tiles by `cp.async`, S0's columns and rows through
// registers, zero past the head. With `ready` a chunk waits for its ticket.
template <int NJ>
__device__ void kron_entry_prods_t(const float* __restrict__ pk, const float* __restrict__ epk,
                                   const float* __restrict__ dytil, const float* s0,
                                   const float* states, float* __restrict__ ep,
                                   const unsigned* ready, int B, int T, int H, int dh, int C) {
    extern __shared__ __align__(16) float sm[];
    const int AS = KRON_EPV + 4, MS = 16 * NJ + 4, KV = KRON_EPV;
    const int ABUF = 3 * 64 * AS, BBUF = 2 * KV * MS;
    int nc = gridDim.y, c = blockIdx.y, bh = blockIdx.x, b = bh / H, h = bh - b * H, BH = B * H;
    int d = H * dh, t0 = c * C, L = min(C, T - t0), tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    int e0 = blockIdx.z * 16 * NJ, W = min(16 * NJ, dh - e0);
    long long sz = (long long)dh * dh, n0 = (long long)b * T + t0;
    const float* S = kron_entry(s0, states, bh, c, nc, sz);
    // Row tiles dout, v, γ ⊙ k, each `[64, AS]`; then S0ᵀ and S0 on the slab, `[KV, MS]`.
    const float* A[3] = {dytil + n0 * d + h * dh, pk + kron_pk(2, BH, bh, T, t0, dh),
                         epk + kron_pk(0, BH, bh, T, t0, dh)};
    const int AST[3] = {d, dh, dh};
    bool vec = (dh & 3) == 0;
    int ns = S ? (dh + KV - 1) / KV : 0;
    float acc[3][4][NJ];
#pragma unroll
    for (int p = 0; p < 3; p++)
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < NJ; j++) acc[p][i][j] = 0.0f;

    // S0's slab, four dims a slot q = tid + 256 k: of its columns (S0[e, v] by v) and
    // rows (S0[v, e] by e) as `put` places them.
    float bt[3][4], bn[3][4];
    auto fetch = [&](int v0) {
        float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int k = 0; k < 3; k++) {
            int q = tid + 256 * k, e = q >> 3, v4 = 4 * (q & 7);
            int rv = q / (4 * NJ), rc = 4 * (q - rv * (4 * NJ)), vr = v0 + rv;
            const float* ct = S + (long long)(e0 + e) * dh + v0 + v4;
            const float* rt = S + (long long)vr * dh + e0 + rc;
            bool okt = e < W && v0 + v4 < dh, okr = rv < KV && vr < dh && rc < W;
            if (vec) {
                kron_f4(bt[k], okt ? *(const float4*)ct : z);
                kron_f4(bn[k], okr ? *(const float4*)rt : z);
            } else
#pragma unroll
                for (int x = 0; x < 4; x++) {
                    bt[k][x] = okt && v0 + v4 + x < dh ? ct[x] : 0.0f;
                    bn[k][x] = okr && rc + x < W ? rt[x] : 0.0f;
                }
        }
    };
    auto put = [&](float* Bt) {
        float* Bn = Bt + KV * MS;
#pragma unroll
        for (int k = 0; k < 3; k++) {
            int q = tid + 256 * k, e = q >> 3, v4 = 4 * (q & 7);
            int rv = q / (4 * NJ), rc = 4 * (q - rv * (4 * NJ));
            if (e < 16 * NJ)
#pragma unroll
                for (int x = 0; x < 4; x++) Bt[(v4 + x) * MS + e] = bt[k][x];
            if (rv < KV) *(float4*)(Bn + rv * MS + rc) = kron_4f(bn[k]);
        }
    };
    auto copy = [&](float* As, int v0) {
        int w = min(KV, dh - v0);
#pragma unroll
        for (int p = 0; p < 3; p++)
            kron_copy_rows(As + p * 64 * AS, AS, A[p] + v0, AST[p], L, w, vec && (AST[p] & 3) == 0);
        cp_async_commit();
    };
    float* Ab = sm;
    float* Bb = sm + 2 * ABUF;
    // Zeros where the row tiles stop short of a slab: S0's are zero there.
    kron_zero_smem(sm, 2 * (ABUF + BBUF));
    kron_await(ready, bh * nc + c, KRON_TICKETS);
    if (ns > 0) {
        copy(Ab, 0);
        fetch(0);
        put(Bb);
    }
    for (int k = 0; k < ns; k++) {
        cp_async_wait<0>();
        __syncthreads();
        float* As = Ab + (k & 1) * ABUF;
        float* Bt = Bb + (k & 1) * BBUF;
        float* Bn = Bt + KV * MS;
        bool more = k + 1 < ns;
        if (more) {
            copy(Ab + ((k + 1) & 1) * ABUF, (k + 1) * KV);
            fetch((k + 1) * KV);
        }
        int vk = min(KV, dh - k * KV);
#pragma unroll 2
        for (int v = 0; v < vk; v += 4) {
            float4 a[3][4];
#pragma unroll
            for (int p = 0; p < 3; p++)
#pragma unroll
                for (int i = 0; i < 4; i++) a[p][i] = *(const float4*)(As + p * 64 * AS + (4 * ty + i) * AS + v);
#pragma unroll
            for (int x = 0; x < 4; x++) {
                float mt[NJ], mn[NJ];
                kron_row_ld<NJ>(mt, Bt + (v + x) * MS, tx);
                kron_row_ld<NJ>(mn, Bn + (v + x) * MS, tx);
#pragma unroll
                for (int i = 0; i < 4; i++)
#pragma unroll
                    for (int j = 0; j < NJ; j++) {
                        acc[0][i][j] += kron_lane4(a[0][i], x) * mt[j];
                        acc[1][i][j] += kron_lane4(a[1][i], x) * mt[j];
                        acc[2][i][j] += kron_lane4(a[2][i], x) * mn[j];
                    }
            }
        }
        if (more) put(Bb + ((k + 1) & 1) * BBUF);
    }
#pragma unroll
    for (int p = 0; p < 3; p++) {
        float* o = ep + kron_pk(p, BH, bh, T, t0, dh) + e0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int t = 4 * ty + i;
            if (t >= L) continue;
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                int e = kron_col<NJ>(j, tx);
                if (e < W) o[t * dh + e] = acc[p][i][j];
            }
        }
    }
    if (ready && bh == BH - 1 && c == nc - 1 && blockIdx.z == gridDim.z - 1) kron_pdl_wait();
}

// By NJ, the width of a tile in sixteens.
extern "C" __global__ void __launch_bounds__(256)
    kron_entry_prods(const float* __restrict__ pk, const float* __restrict__ epk,
                     const float* __restrict__ dytil, const float* s0, const float* states,
                     float* __restrict__ ep, const unsigned* ready, int nj, int B, int T, int H,
                     int dh, int C) {
    kron_pdl_trigger();
#define KRON_ENTRY_PRODS(n) \
    case n: kron_entry_prods_t<n>(pk, epk, dytil, s0, states, ep, ready, B, T, H, dh, C); break;
    switch (nj) { KRON_ENTRY_PRODS(1) KRON_ENTRY_PRODS(2) KRON_ENTRY_PRODS(3) KRON_ENTRY_PRODS(4) KRON_ENTRY_PRODS(5) }
#undef KRON_ENTRY_PRODS
}
#endif // MMA_TF32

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
extern "C" __global__ void __launch_bounds__(256, 2) kron_pack_mats(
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
            fq[it] = kron_silu(fq[it]) * nq[it];
            fk[it] = kron_silu(fk[it]) * nk[it];
            fv[it] = kron_silu(fv[it]) * nv[it];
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
            bool first = seg[r] == 0;
            epk[kron_pk(0, BH, bh, T, t0, dh) + at] = first ? __expf(gt) * fk[it] : 0.0f;
            if (bwd) epk[kron_pk(2, BH, bh, T, t0, dh) + at] = first ? __expf(gt) * fq[it] : 0.0f;
        }
        __syncthreads();
        // The dims-major plane of `epk`, steps fastest so the stores coalesce.
        {
            float* out = epk + kron_pk(1, BH, bh, T, t0, dh);
            for (int i = tid; i < ES * 64; i += blockDim.x) {
                int w = i >> 6, r = i & 63, e = e0 + w;
                if (r >= L || e >= dh) continue;
                float4 rd = Rd[r * RS + w];
                out[e * L + r] = seg[r] == seg[last] ? __expf(Gf[last * dh + e] - rd.z) * rd.y : 0.0f;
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
    // Zero above the diagonal and past the chunk: the scans sum whole rows.
    for (int i = tid; i < Lc * Lc; i += blockDim.x) {
        int t = i / Lc, j = i - t * Lc;
        out[i] = j > t || t >= L ? 0.0f : X[t * W + j];
    }
}



// Every gradient of a chunk, given the state it enters with S0, the gradient wrt the
// one it ends with dS_L, u, p and dr: wrt the raw q, k, v projections (`xh`, through
// the SiLU) into the q/k/v columns of `dxh`, wrt fpre into `dg`, wrt the β and c
// logits into `dbc`, and each row's share of the a_log gradient into `da [rows, H]`.
// Grid (B·H, chunks): the pair matrices are staged once, then the dims go 16 at a time,
// a warp per 16 steps and 8 dims of a slab. The steps split into blocks of 16; a pair
// of steps in different blocks factors its decay through the earlier block's last
// row or the later block's first, exp(G_t - G_j) = exp(G_t - G_r) exp(G_r - G_j)
// with both factors <= 1, so those pairs are tf32 matrix products. Pairs inside a
// block take their decay one by one. The entry state's products (S0 dout_t)_e,
// (S0 v_t)_e and (S0ᵀ (γ_t ⊙ k_t))_e come from `ep` (`kron_entry_prods`); the final
// state's (dS_L v_t)_e and (dS_Lᵀ (γ_L/γ_t ⊙ k_t))_e are products here, over 16-dim
// tiles of v loaded one ahead, γ_L/γ ⊙ k from the backward's `epk` (`kron_pack`).
#define KRON_YS 20
#define KRON_PS 24
extern "C" __global__ void __launch_bounds__(KRON_POST_THREADS) kron_bwd_post(
    const float* __restrict__ pk, const float* __restrict__ epk, const float* __restrict__ g,
    const float* __restrict__ bc, const float* __restrict__ mats, const float* __restrict__ vdm,
    const float* __restrict__ ep, const float* s0, const float* states, const float* ds_in,
    const float* dstates,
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
    float* Yv = Qp;               // over the planes: a tile of v and γ_L/γ ⊙ k,
    float* Yl = Yv + 64 * YS;     // [64, YS], and of dS_L's rows and columns on the
    float* M1r = Yl + 64 * YS;    // slab, [16 v, PS]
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
    kron_await(ready, bh * nc + c, KRON_TICKETS);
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

    // The tile loads: four steps (tid / 16 + 16i) of one dim (tid % 16) of v, the
    // transposed for γ_L/γ ⊙ k (dims-major in `epk`), and one element of each slice
    // of dS_L and of S0's rows (for dS_L · S0).
    int yw = tid & 15, yt = tid >> 4;
    const float* El = epk + kron_pk(1, BH, bh, T, t0, dh);
    // With vq the step-major tiles go as float4 over four dims of step tid / 4, and
    // the dims-major one over four steps of dim tid / 16.
    bool vq = (dh & 3) == 0 && (L & 3) == 0 && kron_aligned(pk, 16) && kron_aligned(epk, 16) &&
              kron_aligned(dytil, 16);
    int ft = tid >> 2, fw = (tid & 3) * 4, lv = tid >> 4, lt = (tid & 15) * 4;
    float pv[4], pl[4], pm[3];
    auto fetch = [&](int v0, int e0) {
        if (vq) {
            int v = v0 + fw, at = ft * dh + v;
            bool ok = v < dh && ft < L, okl = v0 + lv < dh && lt < L;
            float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 b = ok ? *(const float4*)(V + at) : z;
            float4 e = okl ? *(const float4*)(El + (v0 + lv) * L + lt) : z;
            pv[0] = b.x, pv[1] = b.y, pv[2] = b.z, pv[3] = b.w;
            pl[0] = e.x, pl[1] = e.y, pl[2] = e.z, pl[3] = e.w;
        } else {
            int v = v0 + yw, vt = v0 + yt;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int t = yt + 16 * i, at = t * dh + v, tw = yw + 16 * i;
                pv[i] = v < dh && t < L ? V[at] : 0.0f;
                pl[i] = vt < dh && tw < L ? El[vt * L + tw] : 0.0f;
            }
        }
        bool row = v0 + yw < dh && e0 + yt < dh, col = v0 + yt < dh && e0 + yw < dh;
        int ra = (e0 + yt) * dh + v0 + yw, ca = (v0 + yt) * dh + e0 + yw;
        pm[0] = S0 && row ? S0[ra] : 0.0f;
        pm[1] = row ? dSC[ra] : 0.0f;
        pm[2] = col ? dSC[ca] : 0.0f;
    };
    bool any = dSC != nullptr;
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
            sdot += pm[0] * pm[1];
            if (vq) {
                *(float4*)(Yv + ft * YS + fw) = make_float4(pv[0], pv[1], pv[2], pv[3]);
#pragma unroll
                for (int i = 0; i < 4; i++) Yl[(lt + i) * YS + lv] = pl[i];
            } else
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    int ti = yt + 16 * i, tw = yw + 16 * i;
                    Yv[ti * YS + yw] = pv[i];
                    Yl[tw * YS + yt] = pl[i];
                }
            M1r[yw * PS + yt] = pm[1];
            M1c[yt * PS + yw] = pm[2];
            __syncthreads();
            // The next tile, or the next slab's first.
            if (v0 + 16 < dh) fetch(v0 + 16, e0);
            else if (e0 + ES < dh) fetch(0, e0 + ES);
            if (live)
#pragma unroll
                for (int kk = 0; kk < 16; kk += 8) {
                    KronTf av[4], al[4], b1r[2], b1c[2];
                    auto y = [&](const float* Y) { return [=](int r, int k) { return Y[r * YS + kk + k]; }; };
                    kron_frag_a(av, r0, t4, y(Yv));
                    kron_frag_a(al, r0, t4, y(Yl));
                    int k0 = (kk + t4) * PS + bn, k1 = k0 + 4 * PS;
                    b1r[0] = kron_split(M1r[k0]), b1r[1] = kron_split(M1r[k1]);
                    b1c[0] = kron_split(M1c[k0]), b1c[1] = kron_split(M1c[k1]);
                    kron_mma<false>(s1v, av, b1r);
                    kron_mma<false>(s1k, al, b1c);
                }
            __syncthreads();
        }
        // dS_L · S0 on the slab's key rows, for the last row's G term.
        sdot = kron_row16_sum(sdot);
        if (any && yw == 0 && e0 + yt < dh) dot[e0 + yt] = sdot;
        if (S0)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int t = i < 2 ? r0 : r1, e = c0 + (i & 1);
                if (t >= L || e >= E) continue;
                long long at = (long long)t * dh + e0 + e;
                s0d[i] = ep[kron_pk(0, BH, bh, T, t0, dh) + at];
                s0v[i] = ep[kron_pk(1, BH, bh, T, t0, dh) + at];
                s0k[i] = ep[kron_pk(2, BH, bh, T, t0, dh) + at];
            }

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
    // written, then through a = SiLU(x) to the raw x in `xh`: a warp per
    // NR (step, part) rows, four dims to a lane in passes of 128, every row's loads
    // issued before the first store.
    const int NR = 4;
    bool v4 = (dh & 3) == 0 && kron_aligned(pk, 16) && kron_aligned(dxh, 16) &&
              kron_aligned(dxo, obf ? 8 : 16) && kron_aligned(xh, 16);
    int npass = v4 ? (dh + 127) / 128 : 1;
    for (int r0 = warp * NR; r0 < 3 * L; r0 += nwarp * NR)
    for (int cp = 0; cp < npass; cp++) {
        float4 xv[NR], dv[NR], rv[NR];
        float iv[NR], dt[NR];
        int e4 = 128 * cp + 4 * lane;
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
                rv[u] = on ? *(const float4*)(xh + ro + e4) : z;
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
                              make_float4(s * (dv[u].x - xv[u].x * m) * kron_silu_grad(rv[u].x),
                                          s * (dv[u].y - xv[u].y * m) * kron_silu_grad(rv[u].y),
                                          s * (dv[u].z - xv[u].z * m) * kron_silu_grad(rv[u].z),
                                          s * (dv[u].w - xv[u].w * m) * kron_silu_grad(rv[u].w)),
                              obf);
            } else {
                const float* xr = pk + kron_pk(part, BH, bh, T, t0 + t, dh);
                for (int e = lane; e < dh; e += 32)
                    kron_put(dxo, at + e, s * (dx[e] - xr[e] * m) * kron_silu_grad(xh[at + e]), obf);
            }
        }
    }
    for (int t = tid; t < L; t += blockDim.x) da[(n0 + t) * H + h] = gsum[t];
    if (ready && bh == BH - 1 && c == 0) kron_pdl_wait();
}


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
