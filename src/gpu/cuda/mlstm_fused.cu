// mLSTM chunkwise, FUSED (TFLA — after nx-ai/mlstm_kernels): a whole sequence in
// three launches forward and two backward. The MMA_TF32 fences hold the tensor-core
// twins, compiled only for sm_80+ against the real device arch.
#define MLSTM_STRIDES_G                                                        \
    const long sG_S = 2L * H, sG_B = (long)T * sG_S;
#define MLSTM_STRIDES                                                          \
    const long sX_S = (long)H * (2 * dqk + 2 * dhv), sX_B = (long)T * sX_S;    \
    const long sY_S = (long)H * dhv, sY_H = dhv, sY_B = (long)T * sY_S;        \
    MLSTM_STRIDES_G

// Column offset of each part within its concatenated tensor.
#define MLSTM_OFF_K ((long)H * dqk)
#define MLSTM_OFF_V (2L * (long)H * dqk)
#define MLSTM_OFF_O (2L * (long)H * dqk + (long)H * dhv)
#define MLSTM_OFF_IG (0L)
#define MLSTM_OFF_FG ((long)H)

// Base offset of the (b, h) a block owns, from its flat `bh = b*H + h`. Each tensor
// group (q/k, v/h, gates) passes its own stride pair.
__device__ __forceinline__ long bhBase(int bh, int H, long sB, long sH) {
    return (long)(bh / H) * sB + (long)(bh % H) * sH;
}

// Where head `bh % H` of each part starts. q/k are `dqk` apart per head, v `dhv`,
// and the gates one element; the part's own column offset is added on top.
#define Q_BASE(bh) (bhBase((bh), H, sX_B, (long)dqk))
#define K_BASE(bh) (bhBase((bh), H, sX_B, (long)dqk) + MLSTM_OFF_K)
#define V_BASE(bh) (bhBase((bh), H, sX_B, (long)dhv) + MLSTM_OFF_V)
#define Y_BASE(bh) (bhBase((bh), H, sY_B, sY_H))
#define IG_BASE(bh) (bhBase((bh), H, sG_B, 1L) + MLSTM_OFF_IG)
#define FG_BASE(bh) (bhBase((bh), H, sG_B, 1L) + MLSTM_OFF_FG)

// Sum across a warp, every lane left holding the total. The order is the shuffle
// tree's, which the shape alone decides — unlike an atomic, whose order is the
// scheduler's and so is not reproducible run to run.
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// SHAPE CONSTANTS. Built with -DMLSTM_SPEC the shape parameters are literals from
// NVRTC, matching how the reference passes them as `tl.constexpr`; the kernels then
// fold their padded dims, give every strided loop a static trip count, and drop the
// pad branches. Without it they stay the runtime arguments they always were, so the
// generic kernels are unchanged.
#if MLSTM_SPEC
#define MLSTM_SHAPE_ARGS \
    int T, int arg_L, int NC, int arg_dqk, int arg_dhv, int CARRY, int arg_H
#define MLSTM_SHAPE_BIND                                                       \
    (void)arg_L; (void)arg_dqk; (void)arg_dhv; (void)arg_H;                    \
    const int L = MLSTM_L, dqk = MLSTM_DQK, dhv = MLSTM_DHV, H = MLSTM_H;      \
    MLSTM_STRIDES
#define MLSTM_NTHREADS MLSTM_THREADS
// `sRed` is a static array, so it must be sized at compile time; specialized it is
// exactly the launch width instead of the generic build's worst case.
#define MLSTM_NTHREADS_MAX MLSTM_THREADS
#else
#define MLSTM_SHAPE_ARGS \
    int T, int L, int NC, int dqk, int dhv, int CARRY, int H
#define MLSTM_SHAPE_BIND MLSTM_STRIDES
#define MLSTM_NTHREADS blockDim.x
#define MLSTM_NTHREADS_MAX 1024
#endif

// Head-dim slice width for the two parallel kernels (the reference's `siz_b_DHQK`).
#ifndef MLSTM_KT
#define MLSTM_KT 32
#endif

// The `dhv` twin of MLSTM_KT (the reference's `siz_b_DHHV`). In the FORWARD this
// slices the output columns rather than a contraction, so no slice needs
// accumulating across iterations; in the backward `dhv` IS a contraction (phases 4
// and 5), which is why this must be a multiple of 16 and not just of the mma's N.
#ifndef MLSTM_VT
#define MLSTM_VT 64
#endif

// Gate preprocessing for a whole sequence: one block per (b, h). Everything the
// chunk state needs that is a pure function of the gates, so neither heavy kernel
// carries any stabilizer logic of its own. Within chunk k of length `len`:
//   fc[k][j] = Σ_{j'<=j} logsigmoid(f[k*L + j'])           (their vecB)
extern "C" __global__ void mlstm_fw_gates(
    const float* gates,
    float* fcb, float* avec, float* gvec, float* mst,
    int T, int L, int NC, int CARRY, int H) {
    MLSTM_STRIDES_G
    const int bh = blockIdx.x, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    const long igbase = IG_BASE(bh), fgbase = FG_BASE(bh);
    const long kbase = (long)bh * NC;
    float* mrow = mst + (long)bh * (NC + 1);

    extern __shared__ float sh[];
    float* sFcLast = sh;          // [NC]
    float* sMloc = sFcLast + NC;  // [NC]  the chunk-local row max, before the scan

    for (int k = warp; k < NC; k += nwarps) {
        const int c0 = k * L, len = min(L, T - c0);
        float fc = (lane < len) ? log_sigmoid(gates[fgbase + (long)(c0 + lane) * sG_S]) : 0.0f;
        for (int off = 1; off < 32; off <<= 1) {
            const float v = __shfl_up_sync(0xffffffffu, fc, off);
            if (lane >= off) fc += v;
        }
        const float fc_last = __shfl_sync(0xffffffffu, fc, len - 1);
        const float igv = (lane < len) ? gates[igbase + (long)(c0 + lane) * sG_S] : 0.0f;
        const float d = (lane < len) ? (fc_last - fc + igv) : -1e30f;
        float mx = d;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if (lane < L) {
            fcb[(kbase + k) * L + lane] = fc;
            avec[(kbase + k) * L + lane] = d;
        }
        if (lane == 0) {
            sFcLast[k] = fc_last;
            sMloc[k] = mx;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float m = CARRY ? mrow[0] : 0.0f;
        mrow[0] = m;
        for (int k = 0; k < NC; ++k) {
            const float mn = fmaxf(sMloc[k], sFcLast[k] + m);
            gvec[kbase + k] = expf(sFcLast[k] + m - mn);
            m = mn;
            mrow[k + 1] = m;
        }
    }
    __syncthreads();

    for (int k = warp; k < NC; k += nwarps) {
        if (lane < L) {
            float* p = avec + (kbase + k) * L + lane;
            *p = expf(*p - mrow[k + 1]);
        }
    }
}

// dψ, for every timestep, once. Both backward kernels need it and the reduction it
// costs is over the whole `dhv` row, so it is a launch of its own rather than the
// same sum computed twice.
extern "C" __global__ void mlstm_bw_dqn(
    const float* dytil, const slab_t* ytil, const float* psiv,
    const float* qnv, const float* msv, float* dqnv,
    int N, int T, int dhv, int H) {
    const int w = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (w >= N) return;
    const int lane = threadIdx.x & 31;
    const long gy = (long)w * dhv;

    float red = 0.0f;
    for (int v = lane; v < dhv; v += 32) red += dytil[gy + v] * slab_ld(ytil, gy + v);
    red = warp_sum(red);
    if (lane == 0) {
        // The scalars are `[BH, T]`, so the (b, t, h) this warp owns has to be rebuilt.
        const int h = w % H, bt = w / H, t = bt % T;
        const long gt = (long)((bt / T) * H + h) * T + t;
        const float qn = qnv[gt];
        const float dpsi = -red / psiv[gt];
        dqnv[gt] = (fabsf(qn) > expf(-msv[gt])) ? ((qn > 0.0f ? 1.0f : -1.0f) * dpsi) : 0.0f;
    }
}

// Tensor-core dots (sm_80+): the m16n8k16 bf16 primitives these kernels contract
// on live in `mma.cu`, which the batched sLSTM shares.
#if MMA_TF32

// Four consecutive elements as bf16 bits, two per word in memory order. `i` must be
// a multiple of 4 and the pointer 16-byte aligned: one 8- or 16-byte load replaces
// four scalar ones, which is what the staging loops stall on.
__device__ __forceinline__ uint2 slab_ld4_bf16(const slab_t* p, long i) {
#ifdef SLAB_BF16
    return *reinterpret_cast<const uint2*>(p + i);
#else
    float4 f = *reinterpret_cast<const float4*>(p + i);
    return make_uint2(bf16_pair(to_bf16(f.x), to_bf16(f.y)),
                      bf16_pair(to_bf16(f.z), to_bf16(f.w)));
#endif
}
__device__ __forceinline__ float4 slab_ld4(const slab_t* p, long i) {
#ifdef SLAB_BF16
    uint2 w = *reinterpret_cast<const uint2*>(p + i);
    return make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u),
                       __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u));
#else
    return *reinterpret_cast<const float4*>(p + i);
#endif
}
__device__ __forceinline__ uint2 f32_ld4_bf16(const float* p, long i) {
    float4 f = *reinterpret_cast<const float4*>(p + i);
    return make_uint2(bf16_pair(to_bf16(f.x), to_bf16(f.y)),
                      bf16_pair(to_bf16(f.z), to_bf16(f.w)));
}
__device__ __forceinline__ bool aligned16(const void* p) {
    return ((unsigned long long)p & 15ull) == 0;
}

// One block per (chunk, bh) — all chunks at once. Intra-chunk attention plus the
// read-out of the incoming state:
//   num[t] = Σ_j (D̄⊙S)[t][j]·V[j] + b[t]·(Q[t]·C_prevᵀ)
#if MLSTM_SPEC
// Without a cap the backbone shape compiles to 99 registers forward and 70 backward,
// fewer blocks per SM than shared memory allows.
#define MLSTM_FWP_BOUNDS __launch_bounds__(MLSTM_THREADS, 1024 / MLSTM_THREADS)
#else
#define MLSTM_FWP_BOUNDS
#endif
extern "C" __global__ MLSTM_FWP_BOUNDS void mlstm_fw_parallel(
    const slab_t* qkv, const float* gates, const float* fcb,
    const bf16s_t* cst, const float* nst, const float* mst,
    slab_t* ytil, float* msv, float* psiv, float* qnv,
    MLSTM_SHAPE_ARGS) {
    MLSTM_SHAPE_BIND
    int k = blockIdx.x, bh = blockIdx.y;
    int tid = threadIdx.x, nthreads = blockDim.x;
    int warp = tid >> 5, nwarps = nthreads >> 5;
    int c0 = k * L;
    int len = min(L, T - c0);
    const int has_state = (k > 0) || CARRY;

    const int LP = (L + 15) & ~15;    // rows -> multiple of the mma M
    const int KP = (dqk + 15) & ~15;  // dqk  -> multiple of the mma K
    const int VP = (dhv + 7) & ~7;    // dhv  -> multiple of the mma N
    const int KT = (MLSTM_KT < KP) ? MLSTM_KT : KP;
    const int VT = (MLSTM_VT < VP) ? MLSTM_VT : VP;
    const int NKT = (KP + KT - 1) / KT;
    const int NVT = (VP + VT - 1) / VT;
    const int LS = LP + 1, LA = VT + 1;                       // +1: fp32 bank pad
    const int LQ = BF16_LD(KT), LV = BF16_LD(VT), LD = BF16_LD(LP);

    extern __shared__ float sh[];
    float* sDS = sh;                  // [LP, LS]
    float* sN  = sDS + LP * LS;       // [KT]
    float* sFc = sN + KT;             // [LP]
    float* sIg = sFc + LP;            // [LP]
    float* sM  = sIg + LP;            // [LP]
    float* sB  = sM + LP;             // [LP]
    float* sQn = sB + LP;             // [LP]
    float* sQi = sQn + LP;            // [LP]  Q·n_prev, accumulated over dqk slices
    float* sAcc = sQi + LP;           // [LP, LA] the output tile's running sum
    bf16s_t* sQ  = (bf16s_t*)(sAcc + LP * LA);  // [LP, LQ]  one dqk slice
    bf16s_t* sK  = sQ + (long)LP * LQ;          // [LP, LQ]  one dqk slice
    bf16s_t* sV  = sK + (long)LP * LQ;          // [LP, LV]  one dhv slice
    bf16s_t* sC  = sV + (long)LP * LV;          // [VT, LQ]  one (dhv, dqk) tile
    bf16s_t* sDSb = sC + (long)VT * LQ;         // [LP, LD]

    for (int j = tid; j < LP; j += nthreads) {
        sFc[j] = (j < L)   ? fcb[((long)bh * NC + k) * L + j] : 0.0f;
        sIg[j] = (j < len) ? gates[IG_BASE(bh) + (long)(c0 + j) * sG_S]                   : 0.0f;
        sQi[j] = 0.0f;
    }
    float m_prev = mst[(long)bh * (NC + 1) + k];
    __syncthreads();

    for (int t = tid; t < LP; t += nthreads) {
        float mx = 0.0f, b = 0.0f;
        if (t < len) {
            float fct = sFc[t];
            mx = fct + m_prev;
            for (int j = 0; j <= t; ++j) mx = fmaxf(mx, fct - sFc[j] + sIg[j]);
            b = expf(fct + m_prev - mx);
        }
        sM[t] = mx;
        sB[t] = b;
    }

    int mtile = LP >> 4, ntile = LP >> 3;

    // See `mlstm_bw_parallel`: 4 elements per thread when aligned, same bits.
    const bool vec = (dqk % 4 == 0) && (dhv % 4 == 0) && (KT % 4 == 0) && (VT % 4 == 0)
        && aligned16(qkv) && aligned16(cst);
    const int KT4 = KT / 4, VT4 = VT / 4;

    #pragma unroll 1
    for (int kt = 0; kt < NKT; ++kt) {
        int q0 = kt * KT;
        __syncthreads();
        if (vec) {
            for (int e = tid; e < LP * KT4; e += nthreads) {
                int t = e / KT4, qs = (e - t * KT4) * 4, q = q0 + qs;
                uint2 qa = make_uint2(0u, 0u), ka = qa;
                if ((t < len) && (q < dqk)) {
                    long off = Q_BASE(bh) + (long)(c0 + t) * sX_S + q;
                    qa = slab_ld4_bf16(qkv, off);
                    ka = slab_ld4_bf16(qkv, off + MLSTM_OFF_K);
                }
                *reinterpret_cast<uint2*>(sQ + t * LQ + qs) = qa;
                *reinterpret_cast<uint2*>(sK + t * LQ + qs) = ka;
            }
        } else {
            for (int e = tid; e < LP * KT; e += nthreads) {
                int t = e / KT, qs = e - t * KT, q = q0 + qs;
                int ok = (t < len) && (q < dqk);
                long off = Q_BASE(bh) + (long)(c0 + t) * sX_S + q;
                sQ[t * LQ + qs] = to_bf16(ok ? slab_ld(qkv, off) : 0.0f);
                sK[t * LQ + qs] = to_bf16(ok ? slab_ld(qkv, off + MLSTM_OFF_K) : 0.0f);
            }
        }
        for (int e = tid; e < KT; e += nthreads) {
            int q = q0 + e;
            sN[e] = (has_state && q < dqk) ? nst[((long)bh * (NC + 1) + k) * dqk + q] : 0.0f;
        }
        __syncthreads();

        for (int tile = warp; tile < mtile * ntile; tile += nwarps) {
            int m0 = (tile / ntile) << 4, n0 = (tile % ntile) << 3;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            unsigned a[4], b[2];
            for (int k0 = 0; k0 < KT; k0 += 16) {
                ldm_a_mk(a, sQ, LQ, m0, k0);
                ldm_b_nk(b, sK, LQ, k0, n0);
                mma_bf16(d, a, b);
            }
            for (int i = 0; i < 4; ++i) {
                int t = m0 + mma_row(i), j = n0 + mma_col(i);
                float prev = (kt == 0) ? 0.0f : sDS[t * LS + j];
                float val = prev + d[i];
                if (kt == NKT - 1) {
                    val = (t < len && j <= t)
                        ? expf(sFc[t] - sFc[j] + sIg[j] - sM[t]) * val : 0.0f;
                    sDSb[t * LD + j] = to_bf16(val);
                }
                sDS[t * LS + j] = val;
            }
        }
        for (int t = tid; t < len; t += nthreads) {
            float qi = 0.0f;
            for (int qs = 0; qs < KT; ++qs) qi += from_bf16(sQ[t * LQ + qs]) * sN[qs];
            sQi[t] += qi;
        }
    }
    __syncthreads();

    for (int t = tid; t < len; t += nthreads) {
        float acc = 0.0f;
        for (int j = 0; j <= t; ++j) acc += sDS[t * LS + j];
        acc += sB[t] * sQi[t];
        sQn[t] = acc;
        long gt = (long)bh * T + c0 + t;
        qnv[gt] = acc;
        msv[gt] = sM[t];
        psiv[gt] = fmaxf(fabsf(acc), expf(-sM[t]));
    }

    int vtile = VT >> 3;
    #pragma unroll 1
    for (int vt = 0; vt < NVT; ++vt) {
        int v0 = vt * VT;
        __syncthreads();
        if (vec) {
            for (int e = tid; e < LP * VT4; e += nthreads) {
                int t = e / VT4, vs = (e - t * VT4) * 4, v = v0 + vs;
                uint2 va = make_uint2(0u, 0u);
                if ((t < len) && (v < dhv))
                    va = slab_ld4_bf16(qkv, V_BASE(bh) + (long)(c0 + t) * sX_S + v);
                *reinterpret_cast<uint2*>(sV + t * LV + vs) = va;
            }
        } else {
            for (int e = tid; e < LP * VT; e += nthreads) {
                int t = e / VT, vs = e - t * VT, v = v0 + vs;
                sV[t * LV + vs] = to_bf16(((t < len) && (v < dhv))
                    ? slab_ld(qkv, V_BASE(bh) + (long)(c0 + t) * sX_S + v) : 0.0f);
            }
        }
        __syncthreads();

        for (int tile = warp; tile < mtile * vtile; tile += nwarps) {
            int m0 = (tile / vtile) << 4, n0 = (tile % vtile) << 3;
            float dintra[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            unsigned a[4], b[2];
            for (int k0 = 0; k0 < LP; k0 += 16) {   // (D̄⊙S)·V, contracting j
                ldm_a_mk(a, sDSb, LD, m0, k0);
                ldm_b_kn(b, sV, LV, k0, n0);
                mma_bf16(dintra, a, b);
            }
            for (int i = 0; i < 4; ++i) {
                int t = m0 + mma_row(i), vs = n0 + mma_col(i);
                sAcc[t * LA + vs] = dintra[i];
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int kt = 0; has_state && kt < NKT; ++kt) {
            int q0 = kt * KT;
            __syncthreads();
            if (vec) {
                for (int e = tid; e < LP * KT4; e += nthreads) {
                    int t = e / KT4, qs = (e - t * KT4) * 4, q = q0 + qs;
                    uint2 qa = make_uint2(0u, 0u);
                    if ((t < len) && (q < dqk))
                        qa = slab_ld4_bf16(qkv, Q_BASE(bh) + (long)(c0 + t) * sX_S + q);
                    *reinterpret_cast<uint2*>(sQ + t * LQ + qs) = qa;
                }
                for (int e = tid; e < VT * KT4; e += nthreads) {
                    int vs = e / KT4, qs = (e - vs * KT4) * 4, v = v0 + vs, q = q0 + qs;
                    uint2 w = make_uint2(0u, 0u);
                    if ((v < dhv) && (q < dqk))
                        w = *reinterpret_cast<const uint2*>(
                            cst + ((long)bh * (NC + 1) + k) * dhv * dqk + (long)v * dqk + q);
                    *reinterpret_cast<uint2*>(sC + vs * LQ + qs) = w;
                }
            } else {
                for (int e = tid; e < LP * KT; e += nthreads) {
                    int t = e / KT, qs = e - t * KT, q = q0 + qs;
                    sQ[t * LQ + qs] = to_bf16(((t < len) && (q < dqk))
                        ? slab_ld(qkv, Q_BASE(bh) + (long)(c0 + t) * sX_S + q) : 0.0f);
                }
                for (int e = tid; e < VT * KT; e += nthreads) {
                    int vs = e / KT, qs = e - vs * KT, v = v0 + vs, q = q0 + qs;
                    sC[vs * LQ + qs] = ((v < dhv) && (q < dqk))
                        ? cst[((long)bh * (NC + 1) + k) * dhv * dqk + (long)v * dqk + q] : 0;
                }
            }
            __syncthreads();
            for (int tile = warp; tile < mtile * vtile; tile += nwarps) {
                int m0 = (tile / vtile) << 4, n0 = (tile % vtile) << 3;
                float dinter[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                unsigned a[4], b[2];
                for (int k0 = 0; k0 < KT; k0 += 16) {
                    ldm_a_mk(a, sQ, LQ, m0, k0);
                    ldm_b_nk(b, sC, LQ, k0, n0);
                    mma_bf16(dinter, a, b);
                }
                for (int i = 0; i < 4; ++i) {
                    int t = m0 + mma_row(i), vs = n0 + mma_col(i);
                    if (t < len && v0 + vs < dhv) sAcc[t * LA + vs] += sB[t] * dinter[i];
                }
            }
        }
        __syncthreads();
        for (int e = tid; e < LP * VT; e += nthreads) {
            int t = e / VT, vs = e - t * VT, v = v0 + vs;
            if (t < len && v < dhv)
                slab_st(ytil, Y_BASE(bh) + (long)(c0 + t) * sY_S + v,
                        sAcc[t * LA + vs] / fmaxf(fabsf(sQn[t]), expf(-sM[t])));
        }
    }
}

// Four consecutive slab values from `p + base + c`, zero past `lim`, widened to fp32.
__device__ __forceinline__ float4 quad_f(const slab_t* p, long base, int c, int lim, bool vec) {
    if (vec) return (c < lim) ? slab_ld4(p, base + c) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4((c < lim) ? slab_ld(p, base + c) : 0.0f,
                       (c + 1 < lim) ? slab_ld(p, base + c + 1) : 0.0f,
                       (c + 2 < lim) ? slab_ld(p, base + c + 2) : 0.0f,
                       (c + 3 < lim) ? slab_ld(p, base + c + 3) : 0.0f);
}

// The same as bf16 bits, two per word in memory order.
__device__ __forceinline__ uint2 quad_b(const slab_t* p, long base, int c, int lim, bool vec) {
    if (vec) return (c < lim) ? slab_ld4_bf16(p, base + c) : make_uint2(0u, 0u);
    return make_uint2(
        bf16_pair(to_bf16((c < lim) ? slab_ld(p, base + c) : 0.0f),
                  to_bf16((c + 1 < lim) ? slab_ld(p, base + c + 1) : 0.0f)),
        bf16_pair(to_bf16((c + 2 < lim) ? slab_ld(p, base + c + 2) : 0.0f),
                  to_bf16((c + 3 < lim) ? slab_ld(p, base + c + 3) : 0.0f)));
}

// The same from an fp32 array.
__device__ __forceinline__ float4 quad_f32(const float* p, long base, int c, int lim, bool vec) {
    if (vec) return (c < lim) ? *reinterpret_cast<const float4*>(p + base + c)
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4((c < lim) ? p[base + c] : 0.0f, (c + 1 < lim) ? p[base + c + 1] : 0.0f,
                       (c + 2 < lim) ? p[base + c + 2] : 0.0f, (c + 3 < lim) ? p[base + c + 3] : 0.0f);
}

// A warp's 16x8 accumulator tile into a row-major [rows, cols] bf16 array at (m0, n0).
// Accumulators 0/1 and 2/3 are column pairs: one 4-byte store each when both fit.
__device__ __forceinline__ void store_tile_bf16(bf16s_t* p, int cols, int rows, int m0, int n0,
                                                const float* d) {
    for (int i = 0; i < 4; i += 2) {
        const int r = m0 + mma_row(i), c = n0 + mma_col(i);
        if (r >= rows) continue;
        bf16s_t* at = p + (long)r * cols + c;
        if (c + 1 < cols && (cols & 1) == 0) {
            *reinterpret_cast<unsigned*>(at) = bf16_pair(to_bf16(d[i]), to_bf16(d[i + 1]));
        } else {
            if (c < cols) at[0] = to_bf16(d[i]);
            if (c + 1 < cols) at[1] = to_bf16(d[i + 1]);
        }
    }
}

// Depth of the dC-scan kernels' cp.async ring. Must match `DCS_STAGES` in ops.rs.
#define DCS_STAGES 4

// Every chunk state. Chunk k's own contribution
//   ΔC_k = Σ_j a_k[j]·V_k[j] ⊗ K_k[j]      [dhv, dqk]
//   Δn_k = Σ_j a_k[j]·K_k[j]               [dqk]
// (`a` carries the stabilizer, see `mlstm_fw_gates`) is folded in as
// C_{k+1} = g_k·C_k + ΔC_k. Each warp owns one 16x8 tile of the state in registers
// and walks the chunks in order, ΔC_k by mma, the next chunks' V and K loading
// meanwhile, so no delta goes through memory. Block (vb, qb) covers dhv rows [16·vb, +16) and
// dqk columns [QB·qb, +QB), QB = 8·nwarps; the vb = 0 blocks also carry n. Writes
// every slot of `cstb` and `nst`, and of `cst` slot NC (and slot 0 when nothing is
// carried in) — the slots anything reads in fp32.
extern "C" __global__ void mlstm_fw_dC_scan(
    const slab_t* qkv, const float* avec, const float* gvec,
    float* cst, float* nst, bf16s_t* cstb,
    MLSTM_SHAPE_ARGS) {
    MLSTM_SHAPE_BIND
    const int bh = blockIdx.y;
    const int tid = threadIdx.x, nthreads = MLSTM_NTHREADS;
    const int warp = tid >> 5, nwarps = nthreads >> 5;
    const int LP = (L + 15) & ~15;
    const int KP = (dqk + 7) & ~7;
    const int QB = nwarps * 8;
    const int NQB = (KP + QB - 1) / QB;
    const int vb = blockIdx.x / NQB, qb = blockIdx.x - vb * NQB;
    const int v0 = vb * 16, q0 = qb * QB;
    const int LVB = BF16_LD(16), LKB = BF16_LD(QB);

    extern __shared__ float sh[];
    float* sG = sh;                         // [NC]  every chunk's state decay
    float* sA = sh + ((NC + 3) & ~3);       // [LP]
    bf16s_t* sV = (bf16s_t*)(sA + LP);      // [LP, LVB]  this block's dhv rows of V, `a` folded in
    bf16s_t* sK = sV + (long)LP * LVB;      // [LP, LKB]  this block's dqk columns of K

    const long kB = K_BASE(bh), vB = V_BASE(bh);
    const long cn = (long)dhv * dqk;
    float* cs = cst + (long)bh * (NC + 1) * cn;
    bf16s_t* cb = cstb + (long)bh * (NC + 1) * cn;
    float* ns = nst + (long)bh * (NC + 1) * dqk;
    const float* g = gvec + (long)bh * NC;
    const bool rec = NC > 1 || CARRY;
    const bool vec = (dqk % 4 == 0) && (dhv % 4 == 0) && aligned16(qkv);
    for (int j = tid; j < NC; j += nthreads) sG[j] = g[j];

    const int n0 = q0 + warp * 8;
    const bool own = n0 < dqk;
    float acc[4];
    for (int i = 0; i < 4; ++i) {
        const int v = v0 + mma_row(i), q = n0 + mma_col(i);
        const bool in = v < dhv && q < dqk;
        acc[i] = (in && CARRY) ? cs[(long)v * dqk + q] : 0.0f;
        if (in && !CARRY) cs[(long)v * dqk + q] = 0.0f;
    }
    if (own) store_tile_bf16(cb, dqk, dhv, v0, n0, acc);
    const int qn = q0 + tid;
    const bool nown = vb == 0 && tid < QB && qn < dqk;
    float nacc = 0.0f;
    if (nown) {
        if (CARRY) nacc = ns[qn];
        else ns[qn] = 0.0f;
    }

    // One slot is a V quad (with its row's `a`) or a K quad (bits in .x/.y).
    const int NV4 = LP * 4, NPF = NV4 + LP * (QB / 4);
    const int PFS = (NPF + nthreads - 1) / nthreads;
    if (PFS > 4) __trap();
    float4 pf[4];
    float pfa[4];
    auto pf_load = [&](int k) {
        const int c0 = k * L, len = min(L, T - c0);
        #pragma unroll
        for (int s = 0; s < PFS; ++s) {
            const int e = tid + s * nthreads;
            pf[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            pfa[s] = 0.0f;
            if (e < NV4) {
                const int j = e >> 2, v = v0 + (e & 3) * 4;
                if (j < L) pfa[s] = avec[((long)bh * NC + k) * L + j];
                if (j < len) pf[s] = quad_f(qkv, vB + (long)(c0 + j) * sX_S, v, dhv, vec);
            } else if (e < NPF) {
                const int ee = e - NV4, j = ee / (QB / 4), q = q0 + (ee - j * (QB / 4)) * 4;
                if (j < len) {
                    const uint2 w = quad_b(qkv, kB + (long)(c0 + j) * sX_S, q, dqk, vec);
                    pf[s].x = __uint_as_float(w.x);
                    pf[s].y = __uint_as_float(w.y);
                }
            }
        }
    };
    auto pf_store = [&](int len) {
        #pragma unroll
        for (int s = 0; s < PFS; ++s) {
            const int e = tid + s * nthreads;
            if (e < NV4) {
                const int j = e >> 2, vs = (e & 3) * 4, v = v0 + vs;
                if (vs == 0) sA[j] = pfa[s];
                const float a = pfa[s];
                const bool r = j < len;
                *reinterpret_cast<uint2*>(sV + j * LVB + vs) = make_uint2(
                    bf16_pair((r && v < dhv) ? to_bf16(a * pf[s].x) : 0,
                              (r && v + 1 < dhv) ? to_bf16(a * pf[s].y) : 0),
                    bf16_pair((r && v + 2 < dhv) ? to_bf16(a * pf[s].z) : 0,
                              (r && v + 3 < dhv) ? to_bf16(a * pf[s].w) : 0));
            } else if (e < NPF) {
                const int ee = e - NV4, j = ee / (QB / 4), qs = (ee - j * (QB / 4)) * 4;
                *reinterpret_cast<uint2*>(sK + j * LKB + qs) =
                    make_uint2(__float_as_uint(pf[s].x), __float_as_uint(pf[s].y));
            }
        }
    };

    // Chunk k from the staged tiles: V with `a` folded in, K, and `a` itself.
    auto step = [&](int k, int len, const bf16s_t* tv, const bf16s_t* tk, const float* ta) {
        if (own) {
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            unsigned a[4], b[2];
            for (int k0 = 0; k0 < LP; k0 += 16) {
                ldm_a_km(a, tv, LVB, 0, k0);
                ldm_b_kn(b, tk, LKB, k0, warp * 8);
                mma_bf16(d, a, b);
            }
            for (int i = 0; i < 4; ++i) acc[i] = rec ? sG[k] * acc[i] + d[i] : d[i];
            store_tile_bf16(cb + (long)(k + 1) * cn, dqk, dhv, v0, n0, acc);
            if (k == NC - 1)
                for (int i = 0; i < 4; ++i) {
                    const int v = v0 + mma_row(i), q = n0 + mma_col(i);
                    if (v < dhv && q < dqk) cs[(long)NC * cn + (long)v * dqk + q] = acc[i];
                }
        }
        // Δn is a matrix-VECTOR product, so there is no dot for the tensor cores here.
        if (nown) {
            float dn = 0.0f;
            for (int j = 0; j < len; ++j) dn += ta[j] * from_bf16(tk[j * LKB + tid]);
            nacc = rec ? sG[k] * nacc + dn : dn;
            ns[(long)(k + 1) * dqk + qn] = nacc;
        }
    };

#ifdef SLAB_BF16
    // A DCS_STAGES-deep cp.async ring: chunks k+1.. are in flight while k is
    // contracted, so the serial chunk walk does not wait a load round trip per chunk.
    const bool fast = (dhv % 16 == 0) && (dqk % 8 == 0) && (sX_S % 8 == 0) && aligned16(qkv);
#else
    const bool fast = false;
#endif
    if (fast) {
        const int LVR = 24;                                  // raw V row: 16 + 8 pad
        const int STAGE = LP + (LP * LVR + LP * LKB) / 2;    // floats per stage
        float* ring = sA + LP + (LP * LVB) / 2;              // after sA and sV
        auto stage_a = [&](int s) { return ring + s * STAGE; };
        auto stage_v = [&](int s) { return (bf16s_t*)(stage_a(s) + LP); };
        auto stage_k = [&](int s) { return stage_v(s) + LP * LVR; };
        auto issue = [&](int k) {
            if (k < NC) {
                const int s = k % DCS_STAGES, c0 = k * L, len = min(L, T - c0);
                const int KC = QB / 8;
                for (int e = tid; e < LP * KC; e += nthreads) {
                    const int j = e / KC, q = q0 + (e - j * KC) * 8;
                    const bool in = j < len && q < dqk;
                    cp_async16(stage_k(s) + j * LKB + (q - q0),
                               qkv + (in ? kB + (long)(c0 + j) * sX_S + q : 0), in ? 16 : 0);
                }
                for (int e = tid; e < LP * 2; e += nthreads) {
                    const int j = e >> 1, v = v0 + (e & 1) * 8;
                    const bool in = j < len;
                    cp_async16(stage_v(s) + j * LVR + (e & 1) * 8,
                               qkv + (in ? vB + (long)(c0 + j) * sX_S + v : 0), in ? 16 : 0);
                }
                for (int j = tid; j < LP; j += nthreads) {
                    const bool in = j < L;
                    cp_async4(stage_a(s) + j, avec + (in ? ((long)bh * NC + k) * L + j : 0), in ? 4 : 0);
                }
            }
            cp_async_commit();
        };
        for (int k = 0; k < DCS_STAGES - 1; ++k) issue(k);
        for (int k = 0; k < NC; ++k) {
            const int s = k % DCS_STAGES, len = min(L, T - k * L);
            cp_async_wait<DCS_STAGES - 2>();
            __syncthreads();
            issue(k + DCS_STAGES - 1);
            const float* ta = stage_a(s);
            const bf16s_t* tvr = stage_v(s);
            for (int e = tid; e < LP * 4; e += nthreads) {
                const int j = e >> 2, vs = (e & 3) * 4;
                const float a = ta[j];
                const bool r = j < len;
                const uint2 w = *reinterpret_cast<const uint2*>(tvr + j * LVR + vs);
                *reinterpret_cast<uint2*>(sV + j * LVB + vs) = make_uint2(
                    bf16_pair(r ? to_bf16(a * __uint_as_float(w.x << 16)) : 0,
                              r ? to_bf16(a * __uint_as_float(w.x & 0xffff0000u)) : 0),
                    bf16_pair(r ? to_bf16(a * __uint_as_float(w.y << 16)) : 0,
                              r ? to_bf16(a * __uint_as_float(w.y & 0xffff0000u)) : 0));
            }
            __syncthreads();
            step(k, len, sV, stage_k(s), ta);
        }
        cp_async_wait<0>();
        return;
    }

    pf_load(0);
    for (int k = 0; k < NC; ++k) {
        const int len = min(L, T - k * L);
        __syncthreads();
        pf_store(len);
        __syncthreads();
        if (k + 1 < NC) pf_load(k + 1);
        step(k, len, sV, sK, sA);
    }
}

// Every chunk's BPTT state, the mirror of `mlstm_fw_dC_scan`. Chunk k's own part
//   ΔdC_k[v][q] = Σ_t b_k[t]·d_num_k[t][v]·Q_k[t][q]      [dhv, dqk]
//   Δdn_k[q]    = Σ_t b_k[t]·d_qn_k[t]·Q_k[t][q]          [dqk]
// is folded in as dC_k = g_k·dC_{k+1} + ΔdC_k, chunks walked from the last. Writes every slot of `dcstb` and `dnst`, and of `dcst` slot 0 (and slot
// NC when nothing is carried in).
extern "C" __global__ void mlstm_bw_dC_scan(
    const slab_t* qkv, const float* dytil, const float* psiv, const float* dqnv,
    const float* fcb, const float* mst, const float* msv, const float* gvec,
    float* dcst, float* dnst, bf16s_t* dcstb,
    MLSTM_SHAPE_ARGS) {
    MLSTM_SHAPE_BIND
    const int bh = blockIdx.y;
    const int tid = threadIdx.x, nthreads = MLSTM_NTHREADS;
    const int warp = tid >> 5, nwarps = nthreads >> 5;
    const int LP = (L + 15) & ~15;
    const int KP = (dqk + 7) & ~7;
    const int QB = nwarps * 8;
    const int NQB = (KP + QB - 1) / QB;
    const int vb = blockIdx.x / NQB, qb = blockIdx.x - vb * NQB;
    const int v0 = vb * 16, q0 = qb * QB;
    const int LVB = BF16_LD(16), LKB = BF16_LD(QB);

    extern __shared__ float sh[];
    float* sG = sh;                         // [NC]  every chunk's state decay
    float* sBD = sh + ((NC + 3) & ~3);      // [LP]  b[t]·d_qn[t]
    bf16s_t* sDN = (bf16s_t*)(sBD + LP);    // [LP, LVB]  this block's dhv columns of d_num, `b` folded in
    bf16s_t* sQ = sDN + (long)LP * LVB;     // [LP, LKB]  this block's dqk columns of Q

    const long qB = Q_BASE(bh), yB = Y_BASE(bh);
    const long cn = (long)dhv * dqk;
    float* cs = dcst + (long)bh * (NC + 1) * cn;
    bf16s_t* cb = dcstb + (long)bh * (NC + 1) * cn;
    float* ns = dnst + (long)bh * (NC + 1) * dqk;
    const float* g = gvec + (long)bh * NC;
    const bool rec = NC > 1 || CARRY;
    const bool vec = (dqk % 4 == 0) && (dhv % 4 == 0) && aligned16(qkv) && aligned16(dytil);
    for (int j = tid; j < NC; j += nthreads) sG[j] = g[j];

    const int n0 = q0 + warp * 8;
    const bool own = n0 < dqk;
    float acc[4];
    for (int i = 0; i < 4; ++i) {
        const int v = v0 + mma_row(i), q = n0 + mma_col(i);
        const bool in = v < dhv && q < dqk;
        acc[i] = (in && CARRY) ? cs[(long)NC * cn + (long)v * dqk + q] : 0.0f;
        if (in && !CARRY) cs[(long)NC * cn + (long)v * dqk + q] = 0.0f;
    }
    if (own) store_tile_bf16(cb + (long)NC * cn, dqk, dhv, v0, n0, acc);
    const int qn = q0 + tid;
    const bool nown = vb == 0 && tid < QB && qn < dqk;
    float nacc = 0.0f;
    if (nown) {
        if (CARRY) nacc = ns[(long)NC * dqk + qn];
        else ns[(long)NC * dqk + qn] = 0.0f;
    }

    // One slot is a dy quad with its row's fcb, msv, ψ and d_qn, or a Q quad (bits
    // in .x/.y). The row scalars become b = exp(fc + m_prev − m), b/ψ and b·d_qn.
    const int NV4 = LP * 4, NPF = NV4 + LP * (QB / 4);
    const int PFS = (NPF + nthreads - 1) / nthreads;
    if (PFS > 4) __trap();
    float4 pf[4], pr[4];
    float m_prev = 0.0f;
    auto pf_load = [&](int k) {
        const int c0 = k * L, len = min(L, T - c0);
        m_prev = mst[(long)bh * (NC + 1) + k];
        #pragma unroll
        for (int s = 0; s < PFS; ++s) {
            const int e = tid + s * nthreads;
            pf[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            pr[s] = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
            if (e < NV4) {
                const int t = e >> 2, v = v0 + (e & 3) * 4;
                if (t < len) {
                    const long gt = (long)bh * T + c0 + t;
                    pr[s] = make_float4(fcb[((long)bh * NC + k) * L + t], msv[gt], psiv[gt], dqnv[gt]);
                    pf[s] = quad_f32(dytil, yB + (long)(c0 + t) * sY_S, v, dhv, vec);
                }
            } else if (e < NPF) {
                const int ee = e - NV4, t = ee / (QB / 4), q = q0 + (ee - t * (QB / 4)) * 4;
                if (t < len) {
                    const uint2 w = quad_b(qkv, qB + (long)(c0 + t) * sX_S, q, dqk, vec);
                    pf[s].x = __uint_as_float(w.x);
                    pf[s].y = __uint_as_float(w.y);
                }
            }
        }
    };
    auto pf_store = [&](int len) {
        #pragma unroll
        for (int s = 0; s < PFS; ++s) {
            const int e = tid + s * nthreads;
            if (e < NV4) {
                const int t = e >> 2, vs = (e & 3) * 4, v = v0 + vs;
                const bool r = t < len;
                const float b = expf(pr[s].x + m_prev - pr[s].y);
                const float bp = b / pr[s].z;
                if (vs == 0) sBD[t] = r ? b * pr[s].w : 0.0f;
                *reinterpret_cast<uint2*>(sDN + t * LVB + vs) = make_uint2(
                    bf16_pair((r && v < dhv) ? to_bf16(bp * pf[s].x) : 0,
                              (r && v + 1 < dhv) ? to_bf16(bp * pf[s].y) : 0),
                    bf16_pair((r && v + 2 < dhv) ? to_bf16(bp * pf[s].z) : 0,
                              (r && v + 3 < dhv) ? to_bf16(bp * pf[s].w) : 0));
            } else if (e < NPF) {
                const int ee = e - NV4, t = ee / (QB / 4), qs = (ee - t * (QB / 4)) * 4;
                *reinterpret_cast<uint2*>(sQ + t * LKB + qs) =
                    make_uint2(__float_as_uint(pf[s].x), __float_as_uint(pf[s].y));
            }
        }
    };

    // Chunk k from the staged d_num (`b` folded in), Q, and b·d_qn.
    auto step = [&](int k, int len, const bf16s_t* tq) {
        if (own) {
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            unsigned a[4], b[2];
            for (int k0 = 0; k0 < LP; k0 += 16) {
                ldm_a_km(a, sDN, LVB, 0, k0);
                ldm_b_kn(b, tq, LKB, k0, warp * 8);
                mma_bf16(d, a, b);
            }
            for (int i = 0; i < 4; ++i) acc[i] = rec ? sG[k] * acc[i] + d[i] : d[i];
            store_tile_bf16(cb + (long)k * cn, dqk, dhv, v0, n0, acc);
            if (k == 0)
                for (int i = 0; i < 4; ++i) {
                    const int v = v0 + mma_row(i), q = n0 + mma_col(i);
                    if (v < dhv && q < dqk) cs[(long)v * dqk + q] = acc[i];
                }
        }
        if (nown) {
            float dn = 0.0f;
            for (int t = 0; t < len; ++t) dn += sBD[t] * from_bf16(tq[t * LKB + tid]);
            nacc = rec ? sG[k] * nacc + dn : dn;
            ns[(long)k * dqk + qn] = nacc;
        }
    };

#ifdef SLAB_BF16
    // The cp.async ring of `mlstm_fw_dC_scan`, walking the chunks from the last.
    const bool fast = (dhv % 16 == 0) && (dqk % 8 == 0) && (sX_S % 8 == 0) && (sY_S % 4 == 0)
        && aligned16(qkv) && aligned16(dytil);
#else
    const bool fast = false;
#endif
    if (fast) {
        const int LYR = 20;                                   // raw dy row: 16 + 4 pad
        const int STAGE = 4 + 4 * LP + LP * LYR + (LP * LKB) / 2;
        float* ring = sBD + LP + (LP * LVB) / 2;              // after sBD and sDN
        auto stage_r = [&](int s) { return ring + s * STAGE; };   // m_prev, then fcb/msv/ψ/d_qn rows
        auto stage_y = [&](int s) { return stage_r(s) + 4 + 4 * LP; };
        auto stage_q = [&](int s) { return (bf16s_t*)(stage_y(s) + LP * LYR); };
        // The i-th chunk walked, from the last.
        auto chunk = [&](int i) { return NC - 1 - i; };
        auto issue = [&](int i) {
            if (i < NC) {
                const int k = chunk(i), s = i % DCS_STAGES, c0 = k * L, len = min(L, T - c0);
                const int KC = QB / 8;
                for (int e = tid; e < LP * KC; e += nthreads) {
                    const int t = e / KC, q = q0 + (e - t * KC) * 8;
                    const bool in = t < len && q < dqk;
                    cp_async16(stage_q(s) + t * LKB + (q - q0),
                               qkv + (in ? qB + (long)(c0 + t) * sX_S + q : 0), in ? 16 : 0);
                }
                for (int e = tid; e < LP * 4; e += nthreads) {
                    const int t = e >> 2, v = v0 + (e & 3) * 4;
                    const bool in = t < len;
                    cp_async16(stage_y(s) + t * LYR + (e & 3) * 4,
                               dytil + (in ? yB + (long)(c0 + t) * sY_S + v : 0), in ? 16 : 0);
                }
                float* r = stage_r(s);
                for (int e = tid; e < 4 * LP + 1; e += nthreads) {
                    if (e == 4 * LP) {
                        cp_async4(r, mst + (long)bh * (NC + 1) + k, 4);
                        continue;
                    }
                    const int which = e / LP, t = e - which * LP;
                    const bool in = t < len;
                    const long gt = (long)bh * T + c0 + t;
                    const float* src = which == 0 ? fcb + ((long)bh * NC + k) * L + t
                                     : which == 1 ? msv + gt
                                     : which == 2 ? psiv + gt : dqnv + gt;
                    cp_async4(r + 4 + e, in ? src : fcb, in ? 4 : 0);
                }
            }
            cp_async_commit();
        };
        for (int i = 0; i < DCS_STAGES - 1; ++i) issue(i);
        for (int i = 0; i < NC; ++i) {
            const int k = chunk(i), s = i % DCS_STAGES, len = min(L, T - k * L);
            cp_async_wait<DCS_STAGES - 2>();
            __syncthreads();
            issue(i + DCS_STAGES - 1);
            const float* r = stage_r(s);
            const float mp = r[0];
            const float *rf = r + 4, *rm = rf + LP, *rp = rm + LP, *rd = rp + LP;
            const float* ty = stage_y(s);
            for (int e = tid; e < LP * 4; e += nthreads) {
                const int t = e >> 2, vs = (e & 3) * 4;
                const bool in = t < len;
                const float b = expf(rf[t] + mp - rm[t]);
                const float bp = b / (in ? rp[t] : 1.0f);
                if (vs == 0) sBD[t] = in ? b * rd[t] : 0.0f;
                const float4 dy = *reinterpret_cast<const float4*>(ty + t * LYR + vs);
                *reinterpret_cast<uint2*>(sDN + t * LVB + vs) = make_uint2(
                    bf16_pair(in ? to_bf16(bp * dy.x) : 0, in ? to_bf16(bp * dy.y) : 0),
                    bf16_pair(in ? to_bf16(bp * dy.z) : 0, in ? to_bf16(bp * dy.w) : 0));
            }
            __syncthreads();
            step(k, len, stage_q(s));
        }
        cp_async_wait<0>();
        return;
    }

    pf_load(NC - 1);
    for (int k = NC - 1; k >= 0; --k) {
        const int len = min(L, T - k * L);
        __syncthreads();
        pf_store(len);
        __syncthreads();
        if (k > 0) pf_load(k - 1);
        step(k, len, sQ);
    }
}

// The intra-chunk backward, one block per (chunk, bh) — the twin of
// `mlstm_fw_parallel`; every contraction in it runs on the tensor cores.
extern "C" __global__ MLSTM_FWP_BOUNDS void mlstm_bw_parallel(
    const slab_t* qkv, const float* gates, const float* fcb,
    const bf16s_t* cst, const float* nst, const float* mst,
    const bf16s_t* dcst, const float* dnst,
    const float* dytil, const float* psiv, const float* dqnv, const float* msv,
    float* dqkv, float* dgates,
    MLSTM_SHAPE_ARGS) {
    MLSTM_SHAPE_BIND
    (void)CARRY;
    const int k = blockIdx.x, bh = blockIdx.y;
    const int tid = threadIdx.x, nthreads = MLSTM_NTHREADS;
    const int warp = tid >> 5, nwarps = nthreads >> 5, lane = tid & 31;
    const int c0 = k * L;
    const int len = min(L, T - c0);

    const int LP = (L + 15) & ~15;
    const int KP = (dqk + 15) & ~15;
    const int VP = (dhv + 15) & ~15;
    const int KT = (MLSTM_KT < KP) ? MLSTM_KT : KP;
    const int NKT = (KP + KT - 1) / KT;
    const int VT = (MLSTM_VT < VP) ? MLSTM_VT : VP;
    const int NVT = (VP + VT - 1) / VT;
    const int LS = LP + 1, LV = VT + 1, LK = KT + 1;      // +1: fp32 bank pad
    const int LQb = BF16_LD(KT), LVb = BF16_LD(VT), LDb = BF16_LD(LP);
    const int LVF = BF16_LD(NVT * VT);
    // Phases 1-4 use the front as three fp32 tiles, phase 5 as all of V and d_num.
    const int FRONT = (2 * LP * LS + LP * LV > LP * LVF) ? 2 * LP * LS + LP * LV : LP * LVF;

    extern __shared__ float sh[];
    float* sDS  = sh;                  // [LP, LS]   DS, then dS
    float* sDds = sDS + LP * LS;       // [LP, LS]   phase 4's dhv contraction
    float* sSt  = sDds + LP * LS;      // [LP, LV]   Σ_q dC·K, summed over dqk slices
    float* sDqx = sh + FRONT;          // [LP, LK]   Σ_v dN·C, summed over dhv slices
    float* sN   = sDqx + LP * LK;      // [KT]
    float* sdN  = sN + KT;             // [KT]
    float* sFc  = sdN + KT;            // [LP]
    float* sIg  = sFc + LP;            // [LP]
    float* sM   = sIg + LP;            // [LP]
    float* sB   = sM + LP;             // [LP]
    float* sA   = sB + LP;             // [LP]
    float* sDQn = sA + LP;             // [LP]
    float* sDfc = sDQn + LP;           // [LP]
    float* sDig = sDfc + LP;           // [LP]
    float* sDa  = sDig + LP;           // [LP]
    float* sDb  = sDa + LP;            // [LP]
    bf16s_t* sQ   = (bf16s_t*)(sDb + LP);   // [LP, LQb]  one dqk slice
    bf16s_t* sK   = sQ + (long)LP * LQb;    // [LP, LQb]  one dqk slice
    bf16s_t* sV   = sK + (long)LP * LQb;    // [LP, LVb]  one dhv slice
    bf16s_t* sDN  = sV + (long)LP * LVb;    // [LP, LVb]  d_num, one dhv slice
    bf16s_t* sC   = sDN + (long)LP * LVb;   // [VT, LQb]  C_{k-1}, one (dhv, dqk) tile
    bf16s_t* sdC  = sC + (long)VT * LQb;    // [VT, LQb]  dC_k,    one (dhv, dqk) tile
    bf16s_t* sDSb = sdC + (long)VT * LQb;   // [LP, LDb]  the narrowed DS / dS
    __shared__ float sRed[MLSTM_NTHREADS_MAX];

    // Staging moves 4 elements per thread when every row offset is a multiple of 4
    // and the sources are 16-byte aligned; otherwise one. Both write the same bits.
    const bool vec = (dqk % 4 == 0) && (dhv % 4 == 0) && (KT % 4 == 0) && (VT % 4 == 0)
        && aligned16(qkv) && aligned16(cst) && aligned16(dcst) && aligned16(dytil);
    const int KT4 = KT / 4, VT4 = VT / 4;

    #define STAGE_QK(q0)                                                              \
        if (vec) {                                                                    \
            for (int e = tid; e < LP * KT4; e += nthreads) {                          \
                int t = e / KT4, q = (e - t * KT4) * 4;                               \
                uint2 qa = make_uint2(0u, 0u), ka = qa;                               \
                if ((t < len) && ((q0) + q < dqk)) {                                  \
                    long base = Q_BASE(bh) + (long)(c0 + t) * sX_S + (q0) + q;        \
                    qa = slab_ld4_bf16(qkv, base);                                    \
                    ka = slab_ld4_bf16(qkv, base + MLSTM_OFF_K);                      \
                }                                                                     \
                *reinterpret_cast<uint2*>(sQ + t * LQb + q) = qa;                     \
                *reinterpret_cast<uint2*>(sK + t * LQb + q) = ka;                     \
            }                                                                         \
        } else {                                                                      \
            for (int e = tid; e < LP * KT; e += nthreads) {                           \
                int t = e / KT, q = e - t * KT;                                       \
                int ok = (t < len) && ((q0) + q < dqk);                               \
                long base = Q_BASE(bh) + (long)(c0 + t) * sX_S + (q0) + q;            \
                sQ[t * LQb + q] = to_bf16(ok ? slab_ld(qkv, base) : 0.0f);            \
                sK[t * LQb + q] = to_bf16(ok ? slab_ld(qkv, base + MLSTM_OFF_K) : 0.0f); \
            }                                                                         \
        }
    #define STAGE_K(q0)                                                               \
        if (vec) {                                                                    \
            for (int e = tid; e < LP * KT4; e += nthreads) {                          \
                int t = e / KT4, q = (e - t * KT4) * 4;                               \
                uint2 ka = make_uint2(0u, 0u);                                        \
                if ((t < len) && ((q0) + q < dqk))                                    \
                    ka = slab_ld4_bf16(qkv, K_BASE(bh) + (long)(c0 + t) * sX_S + (q0) + q); \
                *reinterpret_cast<uint2*>(sK + t * LQb + q) = ka;                     \
            }                                                                         \
        } else {                                                                      \
            for (int e = tid; e < LP * KT; e += nthreads) {                           \
                int t = e / KT, q = e - t * KT;                                       \
                int ok = (t < len) && ((q0) + q < dqk);                               \
                long base = K_BASE(bh) + (long)(c0 + t) * sX_S + (q0) + q;            \
                sK[t * LQb + q] = to_bf16(ok ? slab_ld(qkv, base) : 0.0f);            \
            }                                                                         \
        }
    #define STAGE_STATE(dst, src, slot, v0, q0)                                       \
        if (vec) {                                                                    \
            for (int e = tid; e < VT * KT4; e += nthreads) {                          \
                int vs = e / KT4, q = (e - vs * KT4) * 4;                             \
                uint2 w = make_uint2(0u, 0u);                                         \
                if (((v0) + vs < dhv) && ((q0) + q < dqk))                            \
                    w = *reinterpret_cast<const uint2*>(src                           \
                        + ((long)bh * (NC + 1) + (slot)) * dhv * dqk                  \
                        + (long)((v0) + vs) * dqk + (q0) + q);                        \
                *reinterpret_cast<uint2*>(dst + vs * LQb + q) = w;                    \
            }                                                                         \
        } else {                                                                      \
            for (int e = tid; e < VT * KT; e += nthreads) {                           \
                int vs = e / KT, q = e - vs * KT;                                     \
                int ok = ((v0) + vs < dhv) && ((q0) + q < dqk);                       \
                long off = (long)((v0) + vs) * dqk + (q0) + q;                        \
                dst[vs * LQb + q] =                                                   \
                    ok ? src[((long)bh * (NC + 1) + (slot)) * dhv * dqk + off] : 0;   \
            }                                                                         \
        }
    #define STAGE_N(q0)                                                               \
        for (int e = tid; e < KT; e += nthreads) {                                    \
            int ok = (q0) + e < dqk;                                                  \
            sN[e] = ok ? nst[((long)bh * (NC + 1) + k) * dqk + (q0) + e] : 0.0f;       \
            sdN[e] = ok ? dnst[((long)bh * (NC + 1) + (k + 1)) * dqk + (q0) + e] : 0.0f; \
        }

    // The `v0` slice of V and of d_num.
    #define STAGE_V(v0)                                                               \
        if (vec) {                                                                    \
            for (int e = tid; e < LP * VT4; e += nthreads) {                          \
                int t = e / VT4, vs = (e - t * VT4) * 4, v = (v0) + vs;               \
                uint2 va = make_uint2(0u, 0u), da = va;                               \
                if ((t < len) && (v < dhv)) {                                         \
                    long gv = V_BASE(bh) + (long)(c0 + t) * sX_S + v;                 \
                    long gy = Y_BASE(bh) + (long)(c0 + t) * sY_S + v;                 \
                    float psi = psiv[(long)bh * T + c0 + t];                          \
                    float4 dy = *reinterpret_cast<const float4*>(dytil + gy);         \
                    va = slab_ld4_bf16(qkv, gv);                                      \
                    da = make_uint2(bf16_pair(to_bf16(dy.x / psi), to_bf16(dy.y / psi)), \
                                    bf16_pair(to_bf16(dy.z / psi), to_bf16(dy.w / psi))); \
                }                                                                     \
                *reinterpret_cast<uint2*>(sV + t * LVb + vs) = va;                    \
                *reinterpret_cast<uint2*>(sDN + t * LVb + vs) = da;                   \
            }                                                                         \
        } else {                                                                      \
            for (int e = tid; e < LP * VT; e += nthreads) {                           \
                int t = e / VT, vs = e - t * VT, v = (v0) + vs;                       \
                int ok = (t < len) && (v < dhv);                                      \
                long gv = V_BASE(bh) + (long)(c0 + t) * sX_S + v;                     \
                long gy = Y_BASE(bh) + (long)(c0 + t) * sY_S + v;                     \
                sV[t * LVb + vs] = to_bf16(ok ? slab_ld(qkv, gv) : 0.0f);             \
                sDN[t * LVb + vs] = to_bf16(                                          \
                    ok ? dytil[gy] / psiv[(long)bh * T + c0 + t] : 0.0f);             \
            }                                                                         \
        }

    for (int j = tid; j < LP; j += nthreads) {
        sFc[j] = (j < L)   ? fcb[((long)bh * NC + k) * L + j] : 0.0f;
        sIg[j] = (j < len) ? gates[IG_BASE(bh) + (long)(c0 + j) * sG_S]                   : 0.0f;
        sM[j] = 0.0f; sB[j] = 0.0f; sA[j] = 0.0f; sDQn[j] = 0.0f;
        sDfc[j] = 0.0f; sDig[j] = 0.0f; sDa[j] = 0.0f; sDb[j] = 0.0f;
    }
    float m_prev = mst[(long)bh * (NC + 1) + k];
    __syncthreads();

    float fc_last = sFc[len - 1];
    float m_last = msv[(long)bh * T + c0 + len - 1];
    float gsca = expf(fc_last + m_prev - m_last);

    for (int t = tid; t < len; t += nthreads) {
        long gt = (long)bh * T + c0 + t;
        sM[t] = msv[gt];
        sB[t] = expf(sFc[t] + m_prev - sM[t]);
        sA[t] = expf(fc_last - sFc[t] + sIg[t] - m_last);
        sDQn[t] = dqnv[gt];
    }
    __syncthreads();

    int mtile = LP >> 4, ltile = LP >> 3, vtile = VT >> 3, ktile = KT >> 3;

    for (int e = tid; e < LP * LS; e += nthreads) sDS[e] = 0.0f;
    float dgloc = 0.0f;
    for (int kt = 0; kt < NKT; ++kt) {
        __syncthreads();
        STAGE_QK(kt * KT);
        __syncthreads();

        // DS += Q·Kᵀ over this slice. Each (t, j) belongs to one warp — no atomic.
        for (int tile = warp; tile < mtile * ltile; tile += nwarps) {
            int m0 = (tile / ltile) << 4, n0 = (tile % ltile) << 3;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            unsigned a[4], b[2];
            for (int k0 = 0; k0 < KT; k0 += 16) {
                ldm_a_mk(a, sQ, LQb, m0, k0);
                ldm_b_nk(b, sK, LQb, k0, n0);
                mma_bf16(d, a, b);
            }
            for (int i = 0; i < 4; ++i) {
                int t = m0 + mma_row(i), j = n0 + mma_col(i);
                sDS[t * LS + j] += d[i];
            }
        }

        STAGE_N(kt * KT);
        __syncthreads();
        for (int j = warp; j < len; j += nwarps) {
            float acc = 0.0f, pre_qn = 0.0f;
            for (int q = lane; q < KT; q += 32) {
                acc += sdN[q] * from_bf16(sK[j * LQb + q]);
                pre_qn += from_bf16(sQ[j * LQb + q]) * sN[q];
            }
            acc = warp_sum(acc);
            pre_qn = warp_sum(pre_qn);
            if (lane == 0) {
                sDa[j] += acc;
                sDb[j] += sDQn[j] * pre_qn;
            }
        }
        for (int e = tid; e < KT; e += nthreads) dgloc += sdN[e] * sN[e];
    }
    __syncthreads();
    for (int e = tid; e < LP * LS; e += nthreads) {
        int t = e / LS, j = e - t * LS;
        float val = 0.0f;
        if (t < len && j <= t) val = expf(sFc[t] - sFc[j] + sIg[j] - sM[t]) * sDS[e];
        sDS[e] = val;
        sDSb[t * LDb + j] = to_bf16(val);
    }
    __syncthreads();

    // Phase 3: per dhv slice, St = Σ_q K·dCᵀ over the dqk slices, then dV and the
    // v-side of da/db, and phase 4's dhv contraction. With warps to spare, warps
    // [0, TA) each own one St tile in registers while the others contract dnum and
    // phase 4's tile meanwhile; the next round's K slice and dC tile are in flight
    // while the current one is contracted.
    const int TA = mtile * vtile, TD = mtile * ltile;
    const bool own3 = nwarps >= 2 * TA && nwarps - TA >= TD;
    const int R3 = NVT * NKT;
    // Four bf16 per slot, of the K slice or of the dC tile.
    const int PF3 = (LP * KT4 + VT * KT4 + nthreads - 1) / nthreads;
    const bool use_pf3 = vec && PF3 <= 4;
    uint2 pf3[4];
    #define PF3_LOAD(r)                                                               \
        {                                                                             \
            const int q0_ = ((r) % NKT) * KT, v0_ = ((r) / NKT) * VT;                 \
            _Pragma("unroll")                                                         \
            for (int s = 0; s < PF3; ++s) {                                           \
                const int e = tid + s * nthreads;                                     \
                pf3[s] = make_uint2(0u, 0u);                                          \
                if (e < LP * KT4) {                                                   \
                    const int t = e / KT4, q = (e - t * KT4) * 4;                     \
                    if (t < len && q0_ + q < dqk)                                     \
                        pf3[s] = slab_ld4_bf16(qkv, K_BASE(bh) + (long)(c0 + t) * sX_S + q0_ + q); \
                } else if (e < LP * KT4 + VT * KT4) {                                 \
                    const int ee = e - LP * KT4, vs = ee / KT4, q = (ee - vs * KT4) * 4; \
                    if (v0_ + vs < dhv && q0_ + q < dqk)                              \
                        pf3[s] = *reinterpret_cast<const uint2*>(                     \
                            dcst + ((long)bh * (NC + 1) + k + 1) * dhv * dqk          \
                            + (long)(v0_ + vs) * dqk + q0_ + q);                      \
                }                                                                     \
            }                                                                         \
        }
    #define PF3_STORE()                                                               \
        _Pragma("unroll")                                                             \
        for (int s = 0; s < PF3; ++s) {                                               \
            const int e = tid + s * nthreads;                                         \
            if (e < LP * KT4) {                                                       \
                const int t = e / KT4, q = (e - t * KT4) * 4;                         \
                *reinterpret_cast<uint2*>(sK + t * LQb + q) = pf3[s];                 \
            } else if (e < LP * KT4 + VT * KT4) {                                     \
                const int ee = e - LP * KT4, vs = ee / KT4, q = (ee - vs * KT4) * 4;  \
                *reinterpret_cast<uint2*>(sdC + vs * LQb + q) = pf3[s];               \
            }                                                                         \
        }

    // Phase 4's dhv contraction of tile `tile`, accumulated across the slices.
    auto dds_tile = [&](int tile) {
        int m0 = (tile / ltile) << 4, n0 = (tile % ltile) << 3;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};   // Σ_v dN[t][v]·V[j][v]
        unsigned a[4], b[2];
        for (int k0 = 0; k0 < VT; k0 += 16) {
            ldm_a_mk(a, sDN, LVb, m0, k0);
            ldm_b_nk(b, sV, LVb, k0, n0);
            mma_bf16(d, a, b);
        }
        for (int i = 0; i < 4; ++i) {
            int t = m0 + mma_row(i), j = n0 + mma_col(i);
            sDds[t * LS + j] += d[i];
        }
    };
    // Σ_t DS[t][j]·dN[t][v] of tile `tile`. DS[t][j] is zero for j > t, so
    // contracting over ALL t is the same as t >= j.
    auto dnum_tile = [&](int tile, float* dnum) {
        int m0 = (tile / vtile) << 4, n0 = (tile % vtile) << 3;
        unsigned a[4], b[2];
        for (int k0 = 0; k0 < LP; k0 += 16) {
            ldm_a_km(a, sDSb, LDb, m0, k0);  // Aᵀ in memory: DS is [t, j], we want [j, t]
            ldm_b_kn(b, sDN, LVb, k0, n0);
            mma_bf16(dnum, a, b);
        }
    };
    // dV of tile `tile` from its dnum and the finished St.
    auto dv_tile = [&](int tile, const float* dnum, int v0) {
        int m0 = (tile / vtile) << 4, n0 = (tile % vtile) << 3;
        for (int i = 0; i < 4; ++i) {
            int r = m0 + mma_row(i), vs = n0 + mma_col(i);
            int v = v0 + vs;
            if (r < len && v < dhv) {
                float st = sSt[r * LV + vs];
                dqkv[V_BASE(bh) + (long)(c0 + r) * sX_S + v] = dnum[i] + sA[r] * st;
            }
        }
    };

    if (use_pf3) PF3_LOAD(0);
    for (int e = tid; e < LP * LS; e += nthreads) sDds[e] = 0.0f;
    __syncthreads();
    for (int vt = 0; vt < NVT; ++vt) {
        int v0 = vt * VT;
        __syncthreads();
        STAGE_V(v0);
        if (!own3)
            for (int e = tid; e < LP * LV; e += nthreads) sSt[e] = 0.0f;
        __syncthreads();

        float st[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dnum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int kt = 0; kt < NKT; ++kt) {
            const int r3 = vt * NKT + kt;
            __syncthreads();
            if (use_pf3) {
                PF3_STORE();
            } else {
                STAGE_K(kt * KT);
                STAGE_STATE(sdC, dcst, k + 1, v0, kt * KT);
            }
            __syncthreads();
            if (use_pf3 && r3 + 1 < R3) PF3_LOAD(r3 + 1);
            for (int tile = warp; tile < TA; tile += nwarps) {
                int m0 = (tile / vtile) << 4, n0 = (tile % vtile) << 3;
                float dst[4] = {0.0f, 0.0f, 0.0f, 0.0f};   // Σ_q dC[v][q]·K[j][q]
                unsigned a[4], b[2];
                for (int k0 = 0; k0 < KT; k0 += 16) {
                    ldm_a_mk(a, sK, LQb, m0, k0);
                    ldm_b_nk(b, sdC, LQb, k0, n0);
                    mma_bf16(dst, a, b);
                }
                for (int i = 0; i < 4; ++i) {
                    if (own3) {
                        st[i] += dst[i];
                    } else {
                        int r = m0 + mma_row(i), vs = n0 + mma_col(i);
                        sSt[r * LV + vs] += dst[i];
                    }
                }
            }
            if (own3 && kt == 0 && warp >= TA) {
                if (warp - TA < TD) dds_tile(warp - TA);
                if (warp - TA < TA) dnum_tile(warp - TA, dnum);
            }
        }
        if (own3 && warp < TA) {
            int m0 = (warp / vtile) << 4, n0 = (warp % vtile) << 3;
            for (int i = 0; i < 4; ++i)
                sSt[(m0 + mma_row(i)) * LV + n0 + mma_col(i)] = st[i];
        }
        __syncthreads();

        if (own3) {
            if (warp >= TA && warp - TA < TA) dv_tile(warp - TA, dnum, v0);
        } else {
            for (int tile = warp; tile < TA; tile += nwarps) {
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                dnum_tile(tile, d);
                dv_tile(tile, d, v0);
            }
        }

        for (int r = warp; r < len; r += nwarps) {
            float da = 0.0f;
            for (int vs = lane; vs < VT; vs += 32)
                da += from_bf16(sV[r * LVb + vs]) * sSt[r * LV + vs];
            da = warp_sum(da);
            if (lane == 0) sDa[r] += da;
        }

        if (!own3)
            for (int tile = warp; tile < TD; tile += nwarps) dds_tile(tile);
    }
    #undef PF3_LOAD
    #undef PF3_STORE
    __syncthreads();

    for (int tile = warp; tile < mtile * ltile; tile += nwarps) {
        int m0 = (tile / ltile) << 4, n0 = (tile % ltile) << 3;
        for (int i = 0; i < 4; ++i) {
            int t = m0 + mma_row(i), j = n0 + mma_col(i);
            float out = 0.0f, p = 0.0f;
            if (t < len && j <= t) {
                float dds = sDds[t * LS + j] + sDQn[t];
                p = dds * sDS[t * LS + j];
                out = dds * expf(sFc[t] - sFc[j] + sIg[j] - sM[t]);
            }
            sDds[t * LS + j] = p;
            sDSb[t * LDb + j] = to_bf16(out);
        }
    }
    __syncthreads();
    for (int r = warp; r < len; r += nwarps) {
        float row = 0.0f, col = 0.0f;
        for (int j = lane; j <= r; j += 32) row += sDds[r * LS + j];
        for (int t = r + lane; t < len; t += 32) col += sDds[t * LS + r];
        row = warp_sum(row);
        col = warp_sum(col);
        if (lane == 0) {
            sDfc[r] += row - col;
            sDig[r] += col;
        }
    }
    __syncthreads();

    // Phase 5: dQ and dK, one dqk slice at a time. V and dN stay resident for the
    // whole phase (in the space phases 1-4 used), each warp owns one (dq or dk, tile)
    // pair whose accumulators live in registers across the dhv slices, and the next
    // round's C/dC tile is in flight while the current one is contracted.
    const int T5 = mtile * ktile;
    const int PW = (2 * T5 + nwarps - 1) / nwarps;  // pairs per warp, at most 2
    const int R5 = NKT * NVT;
    // Four bf16 of C or dC per slot; slots cover both tiles of a round.
    const int PF = (2 * VT * KT4 + nthreads - 1) / nthreads;
    const bool use_pf = vec && PF <= 4;
    if (PW > 2) __trap();
    uint2 pf[4];
    #define PF_LOAD(r)                                                                \
        {                                                                             \
            const int q0_ = ((r) / NVT) * KT, v0_ = ((r) % NVT) * VT;                 \
            _Pragma("unroll")                                                         \
            for (int s = 0; s < PF; ++s) {                                            \
                const int e = tid + s * nthreads;                                     \
                const int which = e >= VT * KT4, ee = e - which * VT * KT4;           \
                const int vs = ee / KT4, q = (ee - vs * KT4) * 4;                     \
                pf[s] = make_uint2(0u, 0u);                                           \
                if (e < 2 * VT * KT4 && v0_ + vs < dhv && q0_ + q < dqk)              \
                    pf[s] = *reinterpret_cast<const uint2*>(                          \
                        (which ? dcst : cst)                                          \
                        + ((long)bh * (NC + 1) + k + which) * dhv * dqk               \
                        + (long)(v0_ + vs) * dqk + q0_ + q);                          \
            }                                                                         \
        }
    #define PF_STORE()                                                                \
        _Pragma("unroll")                                                             \
        for (int s = 0; s < PF; ++s) {                                                \
            const int e = tid + s * nthreads;                                         \
            const int which = e >= VT * KT4, ee = e - which * VT * KT4;               \
            const int vs = ee / KT4, q = (ee - vs * KT4) * 4;                         \
            if (e < 2 * VT * KT4)                                                     \
                *reinterpret_cast<uint2*>((which ? sdC : sC) + vs * LQb + q) = pf[s]; \
        }

    bf16s_t* sVf = (bf16s_t*)sh;              // [LP, LVF]  all of V
    bf16s_t* sDNf = sVf + (long)LP * LVF;     // [LP, LVF]  all of d_num
    if (use_pf) PF_LOAD(0);
    if (vec) {
        const int VF4 = (NVT * VT) / 4;
        for (int e = tid; e < LP * VF4; e += nthreads) {
            int t = e / VF4, v = (e - t * VF4) * 4;
            uint2 va = make_uint2(0u, 0u), da = va;
            if ((t < len) && (v < dhv)) {
                long gv = V_BASE(bh) + (long)(c0 + t) * sX_S + v;
                long gy = Y_BASE(bh) + (long)(c0 + t) * sY_S + v;
                float psi = psiv[(long)bh * T + c0 + t];
                float4 dy = *reinterpret_cast<const float4*>(dytil + gy);
                va = slab_ld4_bf16(qkv, gv);
                da = make_uint2(bf16_pair(to_bf16(dy.x / psi), to_bf16(dy.y / psi)),
                                bf16_pair(to_bf16(dy.z / psi), to_bf16(dy.w / psi)));
            }
            *reinterpret_cast<uint2*>(sVf + t * LVF + v) = va;
            *reinterpret_cast<uint2*>(sDNf + t * LVF + v) = da;
        }
    } else {
        for (int e = tid; e < LP * NVT * VT; e += nthreads) {
            int t = e / (NVT * VT), v = e - t * (NVT * VT);
            int ok = (t < len) && (v < dhv);
            long gv = V_BASE(bh) + (long)(c0 + t) * sX_S + v;
            long gy = Y_BASE(bh) + (long)(c0 + t) * sY_S + v;
            sVf[t * LVF + v] = to_bf16(ok ? slab_ld(qkv, gv) : 0.0f);
            sDNf[t * LVF + v] = to_bf16(ok ? dytil[gy] / psiv[(long)bh * T + c0 + t] : 0.0f);
        }
    }

    for (int kt = 0; kt < NKT; ++kt) {
        __syncthreads();
        STAGE_QK(kt * KT);
        STAGE_N(kt * KT);
        __syncthreads();
        // Pair p < T5 is dQ's tile p (dqi, then Σ dqx); p >= T5 is dK's tile p - T5.
        float base[2][4], acc[2][4];
        #pragma unroll
        for (int s = 0; s < PW; ++s) {
            const int p = warp + s * nwarps;
            if (p >= 2 * T5) continue;
            const bool isq = p < T5;
            const int tile = isq ? p : p - T5;
            const int m0 = (tile / ktile) << 4, n0 = (tile % ktile) << 3;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            unsigned a[4], b[2];
            for (int k0 = 0; k0 < LP; k0 += 16) {
                if (isq) {
                    ldm_a_mk(a, sDSb, LDb, m0, k0);   // dS as [t, j], contracting j
                    ldm_b_kn(b, sK, LQb, k0, n0);
                } else {
                    ldm_a_km(a, sDSb, LDb, m0, k0);   // dSᵀ, contracting t
                    ldm_b_kn(b, sQ, LQb, k0, n0);
                }
                mma_bf16(d, a, b);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                base[s][i] = d[i];
                acc[s][i] = isq ? 0.0f : d[i];
            }
        }
        for (int vt = 0; vt < NVT; ++vt) {
            const int v0 = vt * VT, r5 = kt * NVT + vt;
            __syncthreads();
            if (use_pf) {
                PF_STORE();
            } else {
                STAGE_STATE(sC, cst, k, v0, kt * KT);
                STAGE_STATE(sdC, dcst, k + 1, v0, kt * KT);
            }
            __syncthreads();
            if (use_pf && r5 + 1 < R5) PF_LOAD(r5 + 1);
            #pragma unroll
            for (int s = 0; s < PW; ++s) {
                const int p = warp + s * nwarps;
                if (p >= 2 * T5) continue;
                const bool isq = p < T5;
                const int tile = isq ? p : p - T5;
                const int m0 = (tile / ktile) << 4, n0 = (tile % ktile) << 3;
                // dQ: Σ_v dN[t][v]·C[v][q]; dK: Σ_v V[j][v]·dC[v][q].
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                unsigned a[4], b[2];
                for (int k0 = 0; k0 < VT; k0 += 16) {
                    ldm_a_mk(a, isq ? sDNf : sVf, LVF, m0, v0 + k0);
                    ldm_b_kn(b, isq ? sC : sdC, LQb, k0, n0);
                    mma_bf16(d, a, b);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (isq) acc[s][i] += d[i];
                    else acc[s][i] += sA[m0 + mma_row(i)] * d[i];
                }
            }
            for (int e = tid; e < VT * KT; e += nthreads) {
                int vs = e / KT, q = e - vs * KT;
                dgloc += from_bf16(sdC[vs * LQb + q]) * from_bf16(sC[vs * LQb + q]);
            }
        }
        #pragma unroll
        for (int s = 0; s < PW; ++s) {
            const int p = warp + s * nwarps;
            if (p >= 2 * T5) continue;
            const bool isq = p < T5;
            const int tile = isq ? p : p - T5;
            const int m0 = (tile / ktile) << 4, n0 = (tile % ktile) << 3;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = m0 + mma_row(i), qs = n0 + mma_col(i), q = kt * KT + qs;
                if (isq) sDqx[r * LK + qs] = acc[s][i];
                if (r < len && q < dqk) {
                    long gq = Q_BASE(bh) + (long)(c0 + r) * sX_S + q;
                    if (isq)
                        dqkv[gq] = base[s][i] + sB[r] * (acc[s][i] + sDQn[r] * sN[qs]);
                    else
                        dqkv[gq + MLSTM_OFF_K] = acc[s][i] + sA[r] * sdN[qs];
                }
            }
        }
        __syncthreads();
        for (int r = warp; r < len; r += nwarps) {
            float db = 0.0f;
            for (int qs = lane; qs < KT; qs += 32)
                db += from_bf16(sQ[r * LQb + qs]) * sDqx[r * LK + qs];
            db = warp_sum(db);
            if (lane == 0) sDb[r] += db;
        }
    }
    #undef PF_LOAD
    #undef PF_STORE
    __syncthreads();

    sRed[tid] = dgloc;
    __syncthreads();
    for (int s = nthreads / 2; s > 0; s >>= 1) {
        if (tid < s) sRed[tid] += sRed[tid + s];
        __syncthreads();
    }

    for (int j = tid; j < len; j += nthreads) {
        float pa = sDa[j] * sA[j];
        sDig[j] += pa;
        sDfc[j] += sDb[j] * sB[j] - pa;
    }
    __syncthreads();

    if (warp == 0) {
        const int lane = tid;
        const float dfc = (lane < len) ? sDfc[lane] : 0.0f;
        float da_a = (lane < len) ? sDa[lane] * sA[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            da_a += __shfl_xor_sync(0xffffffffu, da_a, off);
        float acc = dfc + ((lane == len - 1) ? (da_a + sRed[0] * gsca) : 0.0f);
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float v = __shfl_down_sync(0xffffffffu, acc, off);
            if (lane + off < 32) acc += v;
        }
        if (lane < len) {
            long gi = IG_BASE(bh) + (long)(c0 + lane) * sG_S;
            long gf = FG_BASE(bh) + (long)(c0 + lane) * sG_S;
            dgates[gf] = acc * (1.0f - stable_sigmoid(gates[gf]));
            dgates[gi] = sDig[lane];
        }
    }
    #undef STAGE_QK
    #undef STAGE_K
    #undef STAGE_STATE
    #undef STAGE_N
    #undef STAGE_V
}

#endif // MMA_TF32
