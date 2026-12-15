// mLSTM parallel/chunkwise core (cpu/mlstm.rs), op-at-a-time: head gather/scatter,
// the gate scans, the chunk A/B terms and their backward twins. One launch per op —
// the reference the fused TFLA kernels in mlstm_fused.cu are checked against.

// Block-wide sum of `v`, returned on thread 0 (garbage on the others).
__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float parts[32];
    if (threadIdx.x < 32) parts[threadIdx.x] = 0.0f;
    __syncthreads();
    for (int off = warpSize / 2; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) parts[wid] = v;
    __syncthreads();
    float t = parts[threadIdx.x & 31];
    if (wid == 0) {
        for (int off = warpSize / 2; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffff, t, off);
    }
    __syncthreads();
    return t;
}

// Block-wide max of `v`, returned on thread 0. Same contract as block_reduce_sum,
// including the identity padding — see the note there.
__device__ __forceinline__ float block_reduce_max(float v) {
    __shared__ float parts[32];
    if (threadIdx.x < 32) parts[threadIdx.x] = -1e30f;
    __syncthreads();
    for (int off = warpSize / 2; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) parts[wid] = v;
    __syncthreads();
    float t = parts[threadIdx.x & 31];
    if (wid == 0) {
        for (int off = warpSize / 2; off > 0; off >>= 1)
            t = fmaxf(t, __shfl_down_sync(0xffffffff, t, off));
    }
    __syncthreads();
    return t;
}

// Inclusive cumulative sum of logσ(f) along T, per row g of [BH, T]. One thread
// per row (the scan is serial but each row is independent; T is small).
extern "C" __global__ void cumsum_logsig(const float* f, float* fc, int T, int BH) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= BH) return;
    float acc = 0.0f;
    for (int t = 0; t < T; ++t) { acc += log_sigmoid(f[g * T + t]); fc[g * T + t] = acc; }
}

// Inclusive scan of `v` across the block, returned per thread. `carry` receives the
// block total. Hillis-Steele within a warp via shuffles, then one pass over warp
// totals in shared memory — O(log n) instead of the serial walk.
__device__ __forceinline__ float block_scan_inclusive(float v, float* carry) {
    __shared__ float wsum[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    for (int off = 1; off < 32; off <<= 1) {
        float n = __shfl_up_sync(0xffffffff, v, off);
        if (lane >= off) v += n;
    }
    if (lane == 31) wsum[wid] = v;
    __syncthreads();
    // Warp 0 scans the per-warp totals (nwarps <= 32).
    if (wid == 0) {
        float w = (lane < nwarps) ? wsum[lane] : 0.0f;
        for (int off = 1; off < 32; off <<= 1) {
            float n = __shfl_up_sync(0xffffffff, w, off);
            if (lane >= off) w += n;
        }
        if (lane < nwarps) wsum[lane] = w;
    }
    __syncthreads();
    float base = (wid > 0) ? wsum[wid - 1] : 0.0f;
    if (carry) *carry = wsum[nwarps - 1];
    return base + v;
}

// `cumsum_logsig` with one BLOCK per row instead of one thread.
extern "C" __global__ void cumsum_logsig_block(const float* f, float* fc, int T, int BH) {
    int g = blockIdx.x;
    if (g >= BH) return;
    const float* fr = f + (long)g * T;
    float* fcr = fc + (long)g * T;
    float running = 0.0f;
    for (int base = 0; base < T; base += blockDim.x) {
        int t = base + threadIdx.x;
        float v = (t < T) ? log_sigmoid(fr[t]) : 0.0f;
        float carry;
        float s = block_scan_inclusive(v, &carry);
        if (t < T) fcr[t] = running + s;
        __syncthreads();
        running += carry;
    }
}

// `revcumsum_dlogsig` with one BLOCK per row; see `cumsum_logsig_block`. The scan
// runs over the reversed row, so lane 0 holds the last element of each tile.
extern "C" __global__ void revcumsum_dlogsig_block(const float* dfc, const float* f, float* df,
                                                    int T, int BH) {
    int g = blockIdx.x;
    if (g >= BH) return;
    const float* dr = dfc + (long)g * T;
    const float* fr = f + (long)g * T;
    float* outr = df + (long)g * T;
    float running = 0.0f;
    for (int base = 0; base < T; base += blockDim.x) {
        int t = T - 1 - base - (int)threadIdx.x;
        float v = (t >= 0) ? dr[t] : 0.0f;
        float carry;
        float s = block_scan_inclusive(v, &carry);
        if (t >= 0) outr[t] = (running + s) * (1.0f - stable_sigmoid(fr[t]));
        __syncthreads();
        running += carry;
    }
}

// Elementwise product out = a ⊙ b (the o-gate: hconcat = o ⊙ yhat).
extern "C" __global__ void mul(float* out, const float* a, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * b[i];
}

// o-gate activation and its product with yhat in one pass.
extern "C" __global__ void ogate_fwd(const slab_t* o, const float* yhat, float* hconcat,
                                     int d, int stride, int off) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d) return;
    long long i = (long long)blockIdx.y * d + c;
    float g = stable_sigmoid(slab_ld(o, (long long)blockIdx.y * stride + off + c));
    hconcat[i] = g * yhat[i];
}

// `ogate_fwd` writing `hconcat` narrow: its only reader is the output projection's
// bf16 GEMM, forward and backward.
// Four columns per thread.
extern "C" __global__ void ogate_fwd_slab(const slab_t* o, const float* yhat, slab_t* hconcat,
                                          int d, int stride, int off) {
    int c = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= d) return;
    long long i = (long long)blockIdx.y * d + c;
    long long oi = (long long)blockIdx.y * stride + off + c;
    if (c + 4 <= d && (d & 3) == 0 && (stride & 3) == 0 && (off & 3) == 0 && slab4_ok(o)
        && slab4_ok(hconcat) && ((unsigned long long)yhat & 15ull) == 0) {
        float4 g = slab_ld4w(o, oi);
        float4 y = *reinterpret_cast<const float4*>(yhat + i);
        slab_st4w(hconcat, i, make_float4(stable_sigmoid(g.x) * y.x, stable_sigmoid(g.y) * y.y,
                                          stable_sigmoid(g.z) * y.z, stable_sigmoid(g.w) * y.w));
        return;
    }
    for (int k = 0; k < 4 && c + k < d; ++k)
        slab_st(hconcat, i + k, stable_sigmoid(slab_ld(o, oi + k)) * yhat[i + k]);
}

// mLSTM chunking (inter-chunk state carry; see gpu/mlstm.rs)

// Extract a chunk: out[BH,L,W] = x[BH, c0..c0+L, W].
extern "C" __global__ void slice_t(const float* x, float* out, int T, int L, int c0,
                                   int W, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int w = idx % W;
    int t = (idx / W) % L;
    int g = idx / (W * L);
    out[idx] = x[((long)g * T + c0 + t) * W + w];
}

// Several `slice_t` calls sharing T, L and c0, fused into one launch.
#define SLICE_BATCH_MAX 8
struct SliceBatch {
    const float* src[SLICE_BATCH_MAX];
    float* dst[SLICE_BATCH_MAX];
    int W[SLICE_BATCH_MAX];
    int off[SLICE_BATCH_MAX + 1];
    int n;
};

extern "C" __global__ void slice_t_batch(SliceBatch b, int T, int L, int c0, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    // n is <= 8, so a linear scan beats a branchy binary search and stays in registers.
    int i = 0;
    while (i + 1 < b.n && idx >= b.off[i + 1]) i++;
    int local = idx - b.off[i];
    int W = b.W[i];
    int w = local % W;
    int t = (local / W) % L;
    int g = local / (W * L);
    b.dst[i][local] = b.src[i][((long)g * T + c0 + t) * W + w];
}

// Batched `unslice_t`; `src` is the chunk and `dst` the full tensor, so the
// indexing is `slice_t_batch`'s with the two sides swapped.
extern "C" __global__ void unslice_t_batch(SliceBatch b, int T, int L, int c0, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int i = 0;
    while (i + 1 < b.n && idx >= b.off[i + 1]) i++;
    int local = idx - b.off[i];
    int W = b.W[i];
    int w = local % W;
    int t = (local / W) % L;
    int g = local / (W * L);
    b.dst[i][((long)g * T + c0 + t) * W + w] = b.src[i][local];
}

// Write a chunk back: dst[BH, c0..c0+L, W] = src[BH,L,W]. Chunks partition T, so
// every destination element is written exactly once — a plain store, not an add.
extern "C" __global__ void unslice_t(float* dst, const float* src, int T, int L, int c0,
                                     int W, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int w = idx % W;
    int t = (idx / W) % L;
    int g = idx / (W * L);
    dst[((long)g * T + c0 + t) * W + w] = src[idx];
}

// out[r] += Σ_w x[r,W+w]·y[r,W+w] — row-wise dot of two [R, W] tensors.
// One block per row: a thread per row would put adjacent lanes W floats apart.
extern "C" __global__ void row_dot_add(float* out, const float* x, const float* y,
                                       int W, int R) {
    int r = blockIdx.x;
    if (r >= R) return;
    long base = (long)r * W;
    float acc = 0.0f;
    for (int w = threadIdx.x; w < W; w += blockDim.x) acc += x[base + w] * y[base + w];
    acc = block_reduce_sum(acc);
    if (threadIdx.x == 0) out[r] += acc;
}

// out[g] += Σ_e x[g,e]·y[g,e] — the per-head reduction behind dg (E = dhv·dqk for
// the C state, dqk for n). One block per group; E is a whole state matrix, so a
// thread per group would walk it alone.
extern "C" __global__ void group_dot_add(float* out, const float* x, const float* y,
                                         int E, int G) {
    int g = blockIdx.x;
    if (g >= G) return;
    long base = (long)g * E;
    float acc = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) acc += x[base + e] * y[base + e];
    acc = block_reduce_sum(acc);
    if (threadIdx.x == 0) out[g] += acc;
}

// Backward of `mlstm_chunk_ab`, ACCUMULATING into the dfc/dig that `mlstm_dfc_dig`
// already wrote from the intra-chunk D̄ (m held const, as everywhere):
//   b_t = exp(fc_t + m_prev − m_t)            → dfc_t += db_t·b_t
//   a_j = exp(fc_last − fc_j + ig_j − m_last) → Pa_j = da_j·a_j;
//                                               dig_j += Pa_j; dfc_j −= Pa_j;
//                                               dfc_last += Σ_j Pa_j
// The Σ_j term lands on the last row, so the thread that owns it also runs the
// (serial, L-long) reduction — no cross-thread race on dfc[last].
extern "C" __global__ void mlstm_chunk_ab_bwd(const float* db, const float* da,
                                              const float* b, const float* a,
                                              float* dfc, float* dig, int L, int BHL) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= BHL) return;
    int t = idx % L, g = idx / L;
    float pa = da[idx] * a[idx];
    float acc = db[idx] * b[idx] - pa;
    dig[idx] += pa;
    if (t == L - 1) {
        for (int j = 0; j < L; ++j) acc += da[g * L + j] * a[g * L + j];
    }
    dfc[idx] += acc;
}

// hierarchical model
// Copy rows of `src` into arbitrary rows of `dst`: dst[row_ids[i], :] = src[i, :].
extern "C" __global__ void scatter_rows(float* dst, const float* src, const unsigned* row_ids,
                                        int dim, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * dim) return;
    int r = i / dim, c = i % dim;
    dst[(long)row_ids[r] * dim + c] = src[i];
}

// dst[dst_ids[i], :] = src[src_ids[i], :] — the encoder readout, where neither side is
// contiguous: rows are picked out of a `[words, tmax]` rectangle and land in window
// order. Doing it as gather-then-scatter would round-trip `rows * dim` floats through
// a temporary.
extern "C" __global__ void route_rows(float* dst, const float* src, const unsigned* src_ids,
                                      const unsigned* dst_ids, int dim, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * dim) return;
    int r = i / dim, c = i % dim;
    dst[(long)dst_ids[r] * dim + c] = src[(long)src_ids[r] * dim + c];
}

// The rectangle side of a readout is affine: groups hold one word length, so word i's
// slot `offset` is row `i * stride + offset`. Only the window side needs a table.
extern "C" __global__ void pack_rows(float* dst, const float* src, const unsigned* ids,
                                     int stride, int offset, int dim, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * dim) return;
    int r = i / dim, c = i % dim;
    dst[(long)ids[r] * dim + c] = src[(long)(r * stride + offset) * dim + c];
}

// unpack: window -> rectangle. dst[i * stride + offset, :] = src[ids[i], :]
extern "C" __global__ void unpack_rows(float* dst, const float* src, const unsigned* ids,
                                       int stride, int offset, int dim, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * dim) return;
    int r = i / dim, c = i % dim;
    dst[(long)(r * stride + offset) * dim + c] = src[(long)ids[r] * dim + c];
}

// Masked softmax cross-entropy (the hierarchical decode loss). Rows with mask==0
// are padding: zero grad, zero loss. `inv` = 1/num_valid (computed host-side), so
// the caller's loss is sum(row_loss)*inv and dlogits = (p − onehot)*inv. The target's
// gradient is −Σ_{j≠t} p_j, not p_t − 1: once every margin passes ~16.6 the fp32 sum
// rounds to 1 and p_t − 1 would be exactly 0.
extern "C" __global__ void masked_softmax_ce(const float* logits, const unsigned* targets,
                                             const unsigned* mask, float* dlogits, float* row_loss,
                                             int C, float inv, int R) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const float* z = logits + (long)r * C;
    float* d = dlogits + (long)r * C;
    if (!mask[r]) {
        for (int j = 0; j < C; ++j) d[j] = 0.0f;
        row_loss[r] = 0.0f;
        return;
    }
    unsigned t = targets[r];
    float mx = -1e30f;
    for (int j = 0; j < C; ++j) mx = fmaxf(mx, z[j]);
    float sum = 0.0f, off = 0.0f;
    for (int j = 0; j < C; ++j) {
        float e = expf(z[j] - mx);
        sum += e;
        if ((unsigned)j != t) off += e;
    }
    row_loss[r] = z[t] == mx ? log1pf(off) : (mx - z[t]) + logf(sum);
    for (int j = 0; j < C; ++j) {
        float p = (unsigned)j == t ? -off / sum : expf(z[j] - mx) / sum;
        d[j] = p * inv;
    }
}

// `masked_softmax_ce` with one BLOCK per row.
extern "C" __global__ void masked_softmax_ce_block(const float* logits, const unsigned* targets,
                                                    const unsigned* mask, float* dlogits,
                                                    float* row_loss, int C, float inv, int R) {
    int r = blockIdx.x;
    if (r >= R) return;
    const float* z = logits + (long)r * C;
    float* d = dlogits + (long)r * C;
    if (!mask[r]) {
        for (int j = threadIdx.x; j < C; j += blockDim.x) d[j] = 0.0f;
        if (threadIdx.x == 0) row_loss[r] = 0.0f;
        return;
    }
    float mx = -1e30f;
    for (int j = threadIdx.x; j < C; j += blockDim.x) mx = fmaxf(mx, z[j]);
    mx = block_reduce_max(mx);
    __shared__ float s_mx;
    if (threadIdx.x == 0) s_mx = mx;
    __syncthreads();
    mx = s_mx;

    unsigned t = targets[r];
    float sum = 0.0f, off = 0.0f;
    for (int j = threadIdx.x; j < C; j += blockDim.x) {
        float e = expf(z[j] - mx);
        sum += e;
        if ((unsigned)j != t) off += e;
    }
    sum = block_reduce_sum(sum);
    off = block_reduce_sum(off);
    __shared__ float s_sum, s_off;
    if (threadIdx.x == 0) {
        s_sum = sum;
        s_off = off;
    }
    __syncthreads();
    sum = s_sum;
    off = s_off;

    if (threadIdx.x == 0) row_loss[r] = z[t] == mx ? log1pf(off) : (mx - z[t]) + logf(sum);
    for (int j = threadIdx.x; j < C; j += blockDim.x) {
        float p = (unsigned)j == t ? -off / sum : expf(z[j] - mx) / sum;
        d[j] = p * inv;
    }
}

// `mlstm_chunk_ab_bwd` with the last-row reduction spread across a block.
extern "C" __global__ void mlstm_chunk_ab_bwd_block(const float* db, const float* da,
                                                     const float* b, const float* a,
                                                     float* dfc, float* dig, int L, int BH) {
    int g = blockIdx.x;
    if (g >= BH) return;
    long base = (long)g * L;
    float part = 0.0f;
    for (int t = threadIdx.x; t < L; t += blockDim.x) {
        long idx = base + t;
        float pa = da[idx] * a[idx];
        dig[idx] += pa;
        dfc[idx] += db[idx] * b[idx] - pa;
        part += pa;
    }
    // Σ_j da·a over the row, added onto the last element only.
    float tot = block_reduce_sum(part);
    if (threadIdx.x == 0) dfc[base + L - 1] += tot;
}

// mLSTM parallel-form backward
// o-gate backward: hconcat = σ(o_pre) ⊙ yhat.
extern "C" __global__ void ogate_bwd(const float* d_hconcat, const slab_t* o, const float* yhat,
                                     slab_t* do_pre, float* d_yhat,
                                     int d, int stride, int off) {
    // Four columns per thread.
    int c = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= d) return;
    long long i = (long long)blockIdx.y * d + c;
    long long oi_idx = (long long)blockIdx.y * stride + off + c;
    if (c + 4 <= d && (d & 3) == 0 && (stride & 3) == 0 && (off & 3) == 0 && slab4_ok(o)
        && slab4_ok(do_pre)
        && (((unsigned long long)d_hconcat | (unsigned long long)yhat
             | (unsigned long long)d_yhat) & 15ull) == 0) {
        float4 dch = *reinterpret_cast<const float4*>(d_hconcat + i);
        float4 y = *reinterpret_cast<const float4*>(yhat + i);
        float4 g = slab_ld4w(o, oi_idx);
        float4 s = make_float4(stable_sigmoid(g.x), stable_sigmoid(g.y),
                               stable_sigmoid(g.z), stable_sigmoid(g.w));
        slab_st4w(do_pre, oi_idx, make_float4(
            dch.x * y.x * s.x * (1.0f - s.x), dch.y * y.y * s.y * (1.0f - s.y),
            dch.z * y.z * s.z * (1.0f - s.z), dch.w * y.w * s.w * (1.0f - s.w)));
        *reinterpret_cast<float4*>(d_yhat + i) =
            make_float4(dch.x * s.x, dch.y * s.y, dch.z * s.z, dch.w * s.w);
        return;
    }
    for (int k = 0; k < 4 && c + k < d; ++k) {
        float dc = d_hconcat[i + k], s = stable_sigmoid(slab_ld(o, oi_idx + k));
        slab_st(do_pre, oi_idx + k, dc * yhat[i + k] * s * (1.0f - s));
        d_yhat[i + k] = dc * s;
    }
}

// Widest head the fused head-norm kernels hold in registers: HN_K elements per lane.
#define HN_K 8

__device__ __forceinline__ float hn_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

// Head RMSNorm of `ytil` and the o-gate in one pass, one warp per (row, head) with the
// group in registers: `yhat = γ ⊙ ytil · inv_rms`, `hconcat = σ(o) ⊙ yhat`. `yhat` is
// written only when non-null. Needs dhv <= 32 * HN_K.
extern "C" __global__ void headnorm_ogate_fwd(const slab_t* ytil, const float* gamma,
                                              const slab_t* o, float* inv_rms, float* yhat,
                                              slab_t* hconcat, int heads, int dhv, int stride,
                                              int off, float eps, int total_groups) {
    int gi = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (gi >= total_groups) return;
    int row = gi / heads;
    int g_off = (gi - row * heads) * dhv;
    long long base = (long long)row * heads * dhv + g_off;
    long long obase = (long long)row * stride + off + g_off;

    float v[HN_K];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < HN_K; ++k) {
        int i = lane + 32 * k;
        v[k] = i < dhv ? slab_ld(ytil, base + i) : 0.0f;
        ss += v[k] * v[k];
    }
    ss = hn_warp_sum(ss);
    float inv = rsqrtf(ss / (float)dhv + eps);
    if (lane == 0) inv_rms[gi] = inv;

    #pragma unroll
    for (int k = 0; k < HN_K; ++k) {
        int i = lane + 32 * k;
        if (i >= dhv) break;
        float y = gamma[g_off + i] * v[k] * inv;
        if (yhat) yhat[base + i] = y;
        slab_st(hconcat, base + i, stable_sigmoid(slab_ld(o, obase + i)) * y);
    }
}

// The mLSTM's dqn for the (b, t, h) whose `[B, T, H]` row-head index is `w`, from
// `red = Σ_v d_ytil·ytil` over its head. The scalars are `[BH, T]`.
__device__ __forceinline__ void mlstm_dqn_store(float red, int w, int T, int H,
                                                const float* psiv, const float* qnv,
                                                const float* msv, float* dqnv) {
    const int h = w % H, bt = w / H, t = bt % T;
    const long gt = (long)((bt / T) * H + h) * T + t;
    const float qn = qnv[gt];
    const float dpsi = -red / psiv[gt];
    dqnv[gt] = (fabsf(qn) > expf(-msv[gt])) ? ((qn > 0.0f ? 1.0f : -1.0f) * dpsi) : 0.0f;
}

// Backward of `headnorm_ogate_fwd`, rebuilding `yhat` from `ytil` and the saved
// `inv_rms`: `do_pre` (the o columns of `dxh`), `d_ytil`, and `dg_prod = d_yhat ⊙ yhat`,
// whose column sums over γ are `dγ`. With `dqnv` it also writes the mLSTM's dqn
// (`mlstm_bw_dqn`) from the `d_ytil` it just made.
extern "C" __global__ void headnorm_ogate_bwd(const float* d_hconcat, const slab_t* o,
                                              const slab_t* ytil, const float* inv_rms,
                                              const float* gamma, slab_t* do_pre,
                                              float* d_ytil, float* dg_prod, int heads,
                                              int dhv, int stride, int off,
                                              int total_groups, const float* psiv,
                                              const float* qnv, const float* msv,
                                              float* dqnv, int T) {
    int gi = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (gi >= total_groups) return;
    int row = gi / heads;
    int g_off = (gi - row * heads) * dhv;
    long long base = (long long)row * heads * dhv + g_off;
    long long obase = (long long)row * stride + off + g_off;
    float inv = inv_rms[gi];

    float y[HN_K], dy[HN_K];
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < HN_K; ++k) {
        int i = lane + 32 * k;
        y[k] = 0.0f;
        dy[k] = 0.0f;
        if (i < dhv) {
            y[k] = gamma[g_off + i] * slab_ld(ytil, base + i) * inv;
            float sg = stable_sigmoid(slab_ld(o, obase + i));
            float dc = d_hconcat[base + i];
            slab_st(do_pre, obase + i, dc * y[k] * sg * (1.0f - sg));
            dy[k] = dc * sg;
            dg_prod[base + i] = dy[k] * y[k];
        }
        s += y[k] * dy[k];
    }
    float s_over_g = hn_warp_sum(s) / (float)dhv;

    float red = 0.0f;
    #pragma unroll
    for (int k = 0; k < HN_K; ++k) {
        int i = lane + 32 * k;
        if (i >= dhv) break;
        float g = gamma[g_off + i];
        float dyt = inv * (g * dy[k] - (y[k] / g) * s_over_g);
        d_ytil[base + i] = dyt;
        red += dyt * slab_ld(ytil, base + i);
    }
    if (dqnv) {
        red = hn_warp_sum(red);
        if (lane == 0) mlstm_dqn_store(red, gi, T, heads, psiv, qnv, msv, dqnv);
    }
}

// Reduce P into the cumulative-log-forget and input-gate grads (m held const):
//   dfc[g,r] = Σ_{j≤r} P[g,r,j] − Σ_{t≥r} P[g,t,r]      (fc_t: +D̄, fc_j: −D̄)
extern "C" __global__ void mlstm_dfc_dig(const float* P, float* dfc, float* dig, int T, int BHT) {
    int idx = blockIdx.x;
    if (idx >= BHT) return;
    int r = idx % T, g = idx / T;
    long gb = (long)g * T * T;
    float rowsum = 0.0f;
    for (int j = threadIdx.x; j <= r; j += blockDim.x) rowsum += P[gb + (long)r * T + j];
    float colsum = 0.0f;
    for (int t = r + threadIdx.x; t < T; t += blockDim.x) colsum += P[gb + (long)t * T + r];
    rowsum = block_reduce_sum(rowsum);
    colsum = block_reduce_sum(colsum);
    if (threadIdx.x != 0) return;
    dfc[idx] = rowsum - colsum;
    dig[idx] = colsum;
}

// Backward of fc = cumsum_t(logσ(f)): dL_s = Σ_{t≥s} dfc[g,t] (reverse cumsum),
// then chain through logσ':  d_f[g,s] = dL_s · (1 − σ(f[g,s])). One thread/row.
extern "C" __global__ void revcumsum_dlogsig(const float* dfc, const float* f, float* df,
                                             int T, int BH) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= BH) return;
    float acc = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
        acc += dfc[g * T + t];
        df[g * T + t] = acc * (1.0f - stable_sigmoid(f[g * T + t]));
    }
}

// SwiGLU backward: from d_mixed (grad wrt gate_act⊙value),
//   d_value = d_mixed ⊙ gate_act
//   d_gate  = d_mixed ⊙ value ⊙ SiLU'(gate_pre),  SiLU'(x) = σ(x)(1 + x(1-σ(x))).
extern "C" __global__ void swiglu_backward(const float* d_mixed, const float* value,
                                           const float* gate_pre, float* d_gate,
                                           float* d_value, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float dm = d_mixed[i];
    float gp = gate_pre[i];
    float s = stable_sigmoid(gp);
    // SiLU(gate_pre), exactly as `swiglu_forward` computed it.
    d_value[i] = dm * (gp * s);
    float sp = s * (1.0f + gp * (1.0f - s));
    d_gate[i] = dm * value[i] * sp;
}

// `swiglu_backward` writing both deltas narrow: every reader (the projections' two
// GEMMs and their bias sums) takes them at bf16.
extern "C" __global__ void swiglu_backward_slab(const float* d_mixed, const float* value,
                                                const float* gate_pre, slab_t* d_gate,
                                                slab_t* d_value, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float dm = d_mixed[i];
    float gp = gate_pre[i];
    float s = stable_sigmoid(gp);
    slab_st(d_value, i, dm * (gp * s));
    float sp = s * (1.0f + gp * (1.0f - s));
    slab_st(d_gate, i, dm * value[i] * sp);
}

// `swiglu_backward_slab` reading `gate_pre` and `value` at the slab width. Four
// elements per thread, as `swiglu_forward_ss`.
__device__ __forceinline__ void swiglu_grad(float dm, float gp, float v, float* dg, float* dv) {
    float s = stable_sigmoid(gp);
    *dv = dm * (gp * s);
    float sp = s * (1.0f + gp * (1.0f - s));
    *dg = dm * v * sp;
}

extern "C" __global__ void swiglu_backward_ss(const float* d_mixed, const slab_t* value,
                                              const slab_t* gate_pre, slab_t* d_gate,
                                              slab_t* d_value, int n) {
    long long i = 4ll * (blockIdx.x * (long long)blockDim.x + threadIdx.x);
    if (i >= n) return;
    if (i + 4 <= n && slab4_ok(value) && slab4_ok(gate_pre) && slab4_ok(d_gate)
        && slab4_ok(d_value) && ((unsigned long long)d_mixed & 15ull) == 0) {
        float4 dm = *reinterpret_cast<const float4*>(d_mixed + i);
        float4 g = slab_ld4w(gate_pre, i), v = slab_ld4w(value, i);
        float4 dg, dv;
        swiglu_grad(dm.x, g.x, v.x, &dg.x, &dv.x);
        swiglu_grad(dm.y, g.y, v.y, &dg.y, &dv.y);
        swiglu_grad(dm.z, g.z, v.z, &dg.z, &dv.z);
        swiglu_grad(dm.w, g.w, v.w, &dg.w, &dv.w);
        slab_st4w(d_gate, i, dg);
        slab_st4w(d_value, i, dv);
        return;
    }
    for (long long j = i; j < i + 4 && j < n; ++j) {
        float dg, dv;
        swiglu_grad(d_mixed[j], slab_ld(gate_pre, j), slab_ld(value, j), &dg, &dv);
        slab_st(d_gate, j, dg);
        slab_st(d_value, j, dv);
    }
}

// The value `slab_st` stores, read back as `slab_ld` would.
__device__ __forceinline__ float slab_round(float v) {
#ifdef SLAB_BF16
    return __bfloat162float(__float2bfloat16(v));
#else
    return v;
#endif
}

// `swiglu_backward_ss` that also adds the column sums of `d_gate` and `d_value` (the two
// projections' bias gradients) into `db_gate` and `db_value`. Four columns per thread;
// each column sums the stored narrow values over the same rows, band split and tree as
// `col_sum_part`, so both sums match it bit for bit. `part` is `[2 * gridDim.y, n]`.
extern "C" __global__ void swiglu_backward_colsum(const slab_t* d_mixed, const slab_t* value,
                                                  const slab_t* gate_pre, slab_t* d_gate,
                                                  slab_t* d_value, float* db_gate,
                                                  float* db_value, float* part,
                                                  unsigned* tickets, int rows, int n,
                                                  int band) {
    extern __shared__ float shcs[];
    __shared__ bool last;
    const int o0 = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nt = blockDim.x * blockDim.y;
    const int r0 = blockIdx.y * band;
    const int r1 = min(r0 + band, rows);
    const bool vec = (n & 3) == 0 && slab4_ok(value) && slab4_ok(gate_pre) && slab4_ok(d_gate)
                     && slab4_ok(d_value) && slab4_ok(d_mixed);
    float sg[4] = {0.0f, 0.0f, 0.0f, 0.0f}, sv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (o0 < n) {
        for (int r = r0 + threadIdx.y; r < r1; r += blockDim.y) {
            long i = (long)r * n + o0;
            if (vec) {
                float4 dm = slab_ld4w(d_mixed, i);
                float4 g = slab_ld4w(gate_pre, i), v = slab_ld4w(value, i);
                float4 dg, dv;
                swiglu_grad(dm.x, g.x, v.x, &dg.x, &dv.x);
                swiglu_grad(dm.y, g.y, v.y, &dg.y, &dv.y);
                swiglu_grad(dm.z, g.z, v.z, &dg.z, &dv.z);
                swiglu_grad(dm.w, g.w, v.w, &dg.w, &dv.w);
                slab_st4w(d_gate, i, dg);
                slab_st4w(d_value, i, dv);
                sg[0] += slab_round(dg.x); sg[1] += slab_round(dg.y);
                sg[2] += slab_round(dg.z); sg[3] += slab_round(dg.w);
                sv[0] += slab_round(dv.x); sv[1] += slab_round(dv.y);
                sv[2] += slab_round(dv.z); sv[3] += slab_round(dv.w);
            } else {
                for (int k = 0; k < 4 && o0 + k < n; ++k) {
                    float dg, dv;
                    swiglu_grad(slab_ld(d_mixed, i + k), slab_ld(gate_pre, i + k), slab_ld(value, i + k),
                                &dg, &dv);
                    slab_st(d_gate, i + k, dg);
                    slab_st(d_value, i + k, dv);
                    sg[k] += slab_round(dg);
                    sv[k] += slab_round(dv);
                }
            }
        }
    }
    // Eight sums per thread: shcs[(2k + which) * nt + tid].
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        shcs[(2 * k) * nt + tid] = sg[k];
        shcs[(2 * k + 1) * nt + tid] = sv[k];
    }
    __syncthreads();
    for (int half = blockDim.y >> 1; half > 0; half >>= 1) {
        if (threadIdx.y < half) {
            #pragma unroll
            for (int s = 0; s < 8; ++s)
                shcs[s * nt + tid] += shcs[s * nt + tid + half * blockDim.x];
        }
        __syncthreads();
    }
    if (threadIdx.y == 0) {
        for (int k = 0; k < 4 && o0 + k < n; ++k) {
            part[(long)blockIdx.y * n + o0 + k] = shcs[(2 * k) * nt + tid];
            part[(long)(gridDim.y + blockIdx.y) * n + o0 + k] = shcs[(2 * k + 1) * nt + tid];
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&tickets[blockIdx.x], 1u) == gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    if (threadIdx.y == 0) {
        for (int k = 0; k < 4 && o0 + k < n; ++k) {
            int o = o0 + k;
            float tg = 0.0f, tv = 0.0f;
            // L2 loads: the other bands were written by other SMs, past this SM's L1.
            for (int p = 0; p < (int)gridDim.y; ++p) {
                tg += __ldcg(&part[(long)p * n + o]);
                tv += __ldcg(&part[(long)(gridDim.y + p) * n + o]);
            }
            db_gate[o] += tg;
            db_value[o] += tv;
        }
    }
    if (tid == 0) tickets[blockIdx.x] = 0;
}

