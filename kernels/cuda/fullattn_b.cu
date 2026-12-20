// Kernel family: fullattn_b. Batched decode (one new token per sequence) of one QSA full-attention layer.
// Semantics: kernels/cuda/fullattn.cu (fa_* kernels, single sequence) and crates/model/src/full_attention.rs.
//
// Tables (device, rewritten per step; see crates/gpu/src/fullattn_b.rs BatchTables):
//   seq_len[b]            i32: length after this step's token (its position is seq_len[b] - 1)
//   seq_pages[b][j]       u32: physical page of logical page j of sequence b, row-major, max_pages per row
// Pool layout: identical to fullattn.cu (page p at p * page_floats; slot (layer, s) at (layer * page_size + s) *
// slot_floats; fields K | V | IdxRaw | IdxPool).
// Batch inputs are compact device arrays, one row per sequence: qf[B][2*n_head*hd] (raw attn_q output, gate in the
// second half of each head), kraw[B][kv_dim], vraw[B][kv_dim], iqraw[B][idx_heads*idx_dim], ikraw[B][idx_dim].
//
// Stages of one decode step (6 launches, independent of B):
//   fab_norm_rope  -> q [B][qw], kn [B][kv_dim], iq [B][iqw]
//   fab_store_kv   -> K, V, IdxRaw of each sequence's new token into its page slot
//   fab_pool_keys  -> IdxPool of the block each sequence completes with this token (if any)
//   fab_scores     -> indexer score per completed block, scores[b][j]
//   fab_select     -> mask[b][j] = 1 for the top (top_k / kpool) blocks by score (CPU order)
//   fab_attn       -> attn[b][h][:] = softmax-attention over kept blocks + tail, times sigmoid(gate)
#include <cuda_runtime.h>
#include <math.h>

typedef unsigned int u32;
typedef unsigned char u8;

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Sum over all threads of the block (blockDim.x a multiple of 32). `red` holds >= 32 floats. Result on every thread.
__device__ float block_sum(float v, float* red) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < nw; i++) r += red[i];
    return r;
}

// xs[0..D) in shared memory: RMSNorm(xs) * w, then IMRoPE on the first n_rot dims at position pos (pairs m, m+n_rot/2).
// Same arithmetic as fullattn.cu::rms_rope_inplace. Every thread of the block must call it. Ends with a barrier.
__device__ void rms_rope_inplace(float* xs, const float* w, int D, int n_rot, double pos, float freq_base, float eps,
                                 float* red) {
    __syncthreads();
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) ss += xs[d] * xs[d];
    ss = block_sum(ss, red);
    float inv = 1.0f / sqrtf(ss / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) xs[d] = xs[d] * inv * w[d];
    __syncthreads();
    int half = n_rot / 2;
    for (int m = threadIdx.x; m < half; m += blockDim.x) {
        double theta = pos * pow((double)freq_base, -2.0 * (double)m / (double)n_rot);
        double s, c;
        sincos(theta, &s, &c);
        double x0 = xs[m], x1 = xs[m + half];
        xs[m] = (float)(x0 * c - x1 * s);
        xs[m + half] = (float)(x0 * s + x1 * c);
    }
    __syncthreads();
}

// Grid (B, n_head + n_head_kv + idx_heads), 256 threads. Segment y selects the source: query heads (qf, gate part
// skipped), key heads (kraw), indexer query heads (iqraw). Position of sequence b is seq_len[b] - 1.
extern "C" __global__ void fab_norm_rope(const float* __restrict__ qf, const float* __restrict__ kraw,
                                         const float* __restrict__ iqraw, const float* __restrict__ q_norm,
                                         const float* __restrict__ k_norm, const float* __restrict__ iq_norm,
                                         float* q, float* kn, float* iq, const int* __restrict__ seq_len,
                                         int n_head, int n_head_kv, int idx_heads, int hd, int idx_dim, int n_rot,
                                         float freq_base, float eps) {
    __shared__ float xs[256];
    __shared__ float red[32];
    int b = blockIdx.x, y = blockIdx.y;
    int qw = n_head * hd, kvw = n_head_kv * hd, iqw = idx_heads * idx_dim;
    const float* src;
    const float* w;
    float* dst;
    int D;
    if (y < n_head) {
        D = hd;
        src = qf + (long long)b * 2 * qw + y * 2 * hd;
        w = q_norm;
        dst = q + (long long)b * qw + y * hd;
    } else if (y < n_head + n_head_kv) {
        int h = y - n_head;
        D = hd;
        src = kraw + (long long)b * kvw + h * hd;
        w = k_norm;
        dst = kn + (long long)b * kvw + h * hd;
    } else {
        int h = y - n_head - n_head_kv;
        D = idx_dim;
        src = iqraw + (long long)b * iqw + h * idx_dim;
        w = iq_norm;
        dst = iq + (long long)b * iqw + h * idx_dim;
    }
    for (int d = threadIdx.x; d < D; d += blockDim.x) xs[d] = src[d];
    rms_rope_inplace(xs, w, D, n_rot, (double)(seq_len[b] - 1), freq_base, eps, red);
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = xs[d];
}

// Grid: B blocks. Writes K (kn[b]), V (vraw[b]) and the raw indexer key (ikraw[b]) of sequence b's new token.
extern "C" __global__ void fab_store_kv(const float* __restrict__ kn, const float* __restrict__ vraw,
                                        const float* __restrict__ ikraw, float* pool, const u32* __restrict__ seq_pages,
                                        int max_pages, const int* __restrict__ seq_len, int page_size,
                                        long long page_floats, int slot_floats, int layer, int kv_dim, int idx_dim) {
    int b = blockIdx.x;
    int pos = seq_len[b] - 1;
    u32 page = seq_pages[(long long)b * max_pages + pos / page_size];
    float* slot = pool + (long long)page * page_floats + ((long long)layer * page_size + pos % page_size) * slot_floats;
    for (int i = threadIdx.x; i < kv_dim; i += blockDim.x) {
        slot[i] = kn[(long long)b * kv_dim + i];
        slot[kv_dim + i] = vraw[(long long)b * kv_dim + i];
    }
    for (int i = threadIdx.x; i < idx_dim; i += blockDim.x) slot[2 * kv_dim + i] = ikraw[(long long)b * idx_dim + i];
}

// Grid: B blocks, 128 threads. If sequence b completes a block with this token (seq_len % kp == 0), its pooled key:
// mean of the kp raw keys of the block, RMSNorm with k_norm, RoPE at the block start; stored in the IdxPool field of
// the block's last slot. Other sequences return immediately (uniform per block).
extern "C" __global__ void fab_pool_keys(float* pool, const u32* __restrict__ seq_pages, int max_pages,
                                         const int* __restrict__ seq_len, int page_size, long long page_floats,
                                         int slot_floats, int layer, int kv_dim, int idx_dim, int kp, int n_rot,
                                         float freq_base, float eps, const float* __restrict__ k_norm) {
    __shared__ float xs[256];
    __shared__ float red[32];
    int b = blockIdx.x;
    int L = seq_len[b];
    if (L % kp != 0) return;
    int first = L - kp;
    int last = L - 1;
    long long lbase = (long long)layer * page_size;
    const u32* pg = seq_pages + (long long)b * max_pages;
    for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
        float acc = 0.f;
        for (int m = first; m < first + kp; m++) {
            const float* slot = pool + (long long)pg[m / page_size] * page_floats + (lbase + m % page_size) * slot_floats;
            acc += slot[2 * kv_dim + d];   // IdxRaw
        }
        xs[d] = acc * (1.0f / (float)kp);
    }
    rms_rope_inplace(xs, k_norm, idx_dim, n_rot, (double)first, freq_base, eps, red);
    float* slot = pool + (long long)pg[last / page_size] * page_floats + (lbase + last % page_size) * slot_floats;
    for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) slot[2 * kv_dim + idx_dim + d] = xs[d];
}

// Grid (B, ceil(max_len / kp / blockDim.x)), 128 threads. scores[b][j] for completed blocks j < seq_len[b] / kp:
// sum_h relu(dot(iq[b][h], pooled_j)) * idx_scale, sequential order as in fullattn.cu::fa_scores.
#define FAB_MAX_IH 8     // indexer heads at most
#define FAB_IQ_MAX 1024  // idx_heads * idx_dim at most (shared copy of one sequence's indexer queries)

extern "C" __global__ void fab_scores(const float* __restrict__ iq, const float* __restrict__ pool,
                                      const u32* __restrict__ seq_pages, int max_pages, const int* __restrict__ seq_len,
                                      int page_size, long long page_floats, int slot_floats, int layer, int kv_dim,
                                      int idx_dim, int idx_heads, int kp, float idx_scale, int max_blocks,
                                      float* scores) {
    __shared__ float siq[FAB_IQ_MAX];
    int b = blockIdx.x;
    int nq = idx_heads * idx_dim;
    for (int i = threadIdx.x; i < nq; i += blockDim.x) siq[i] = iq[(long long)b * nq + i];
    __syncthreads();
    int nd = seq_len[b] / kp;
    int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (j >= nd) return;
    int last = j * kp + kp - 1;
    const float* pooled = pool + (long long)seq_pages[(long long)b * max_pages + last / page_size] * page_floats +
                          ((long long)layer * page_size + last % page_size) * slot_floats + 2 * kv_dim + idx_dim;
    // one sequential dot product per head (same summation order as the CPU and the single-sequence kernel)
    float dot[FAB_MAX_IH];
    #pragma unroll
    for (int h = 0; h < FAB_MAX_IH; h++) dot[h] = 0.f;
    #pragma unroll 8
    for (int d = 0; d < idx_dim; d++) {
        float pv = pooled[d];
        #pragma unroll
        for (int h = 0; h < FAB_MAX_IH; h++) {
            if (h < idx_heads) dot[h] = __fadd_rn(dot[h], __fmul_rn(siq[h * idx_dim + d], pv));
        }
    }
    float score = 0.f;
    for (int h = 0; h < idx_heads; h++) score = __fadd_rn(score, __fmul_rn(fmaxf(dot[h], 0.f), idx_scale));
    scores[(long long)b * max_blocks + j] = score;
}

#define FAB_SEL_SMEM 4096  // scores of up to this many blocks are staged in shared memory

// Grid: B blocks, 256 threads. nd = seq_len[b] / kp completed blocks; keep the `budget` best by score (descending,
// ties to the lower index: rank counting, the CPU order). If nd <= budget every block is kept. mask[b][j] = 1 if kept.
extern "C" __global__ void fab_select(const float* __restrict__ scores, u8* mask, int max_blocks,
                                      const int* __restrict__ seq_len, int kp, int budget) {
    __shared__ float ss[FAB_SEL_SMEM];
    int b = blockIdx.x;
    int nd = seq_len[b] / kp;
    const float* s = scores + (long long)b * max_blocks;
    u8* mk = mask + (long long)b * max_blocks;
    if (nd <= budget) {
        for (int j = threadIdx.x; j < nd; j += blockDim.x) mk[j] = 1;
        return;
    }
    const float* sp = s;
    if (nd <= FAB_SEL_SMEM) {
        for (int i = threadIdx.x; i < nd; i += blockDim.x) ss[i] = s[i];
        __syncthreads();
        sp = ss;
    }
    for (int j = threadIdx.x; j < nd; j += blockDim.x) {
        float sj = sp[j];
        int rank = 0;
        for (int c = 0; c < nd; c++) {
            float sc = sp[c];
            if (sc > sj || (sc == sj && c < j)) rank++;
        }
        mk[j] = rank < budget ? 1 : 0;
    }
}

#define FAB_MAX_NI 8  // head_dim / 32 at most (head_dim <= 256)
// Loop over the lane's dims with a compile-time bound (keeps the per-lane arrays in registers); i < NI is the real bound.
#define FAB_NI_LOOP _Pragma("unroll") for (int i = 0; i < FAB_MAX_NI; i++) if (i < NI)

// Grid (B, n_head), 256 threads = 8 warps. Warp w handles keys m = w, w + 8, ... of its sequence (keys: every position
// <= pos in a kept block, or in the tail [tail_lo, pos]). Lane l owns dims l + 32 i. Per key: one warp_sum for the dot
// product, online softmax per warp; the 8 warp states are merged at the end. Output is 0 when no key is selected
// (as the CPU reference does for an empty selection). attn[b][h][d] = out * sigmoid(gate[b][h][hd + d]).
extern "C" __global__ void fab_attn(const float* __restrict__ q, const float* __restrict__ qf, const float* __restrict__ pool,
                                    const u32* __restrict__ seq_pages, int max_pages, const u8* __restrict__ mask,
                                    int max_blocks, const int* __restrict__ seq_len, float* attn, int page_size,
                                    long long page_floats, int slot_floats, int layer, int n_head, int n_head_kv, int hd,
                                    int kv_dim, int kp, float scale) {
    __shared__ float sm_max[8], sm_l[8];
    __shared__ float sm_acc[8][256];
    int b = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int qw = n_head * hd;
    int L = seq_len[b];
    int pos = L - 1;
    int g = h / (n_head / n_head_kv);
    int nd = L / kp;
    int tail_lo = (L % kp != 0) ? (pos / kp) * kp : L;
    int NI = hd / 32;
    float qr[FAB_MAX_NI], acc[FAB_MAX_NI];
    FAB_NI_LOOP {
        qr[i] = q[(long long)b * qw + h * hd + lane + 32 * i];
        acc[i] = 0.f;
    }
    float run_max = -INFINITY, l = 0.f;
    const u32* pg = seq_pages + (long long)b * max_pages;
    const u8* mk = mask + (long long)b * max_blocks;
    long long lbase = (long long)layer * page_size;
    // Keys are gathered in groups of 4 (warp-uniform decisions) so that their K and V loads are in flight together.
    const int G = 4;
    int cnt = 0, gm[G];
    for (int m = warp;; m += 8) {
        bool done = m > pos;
        if (!done) {
            int blk = m / kp;
            if ((blk < nd && mk[blk]) || m >= tail_lo) gm[cnt++] = m;
        }
        if (cnt == G || (done && cnt > 0)) {
            float kr[G][FAB_MAX_NI], vr[G][FAB_MAX_NI];
            #pragma unroll
            for (int k = 0; k < G; k++) {
                if (k < cnt) {
                    const float* slot = pool + (long long)pg[gm[k] / page_size] * page_floats +
                                        (lbase + gm[k] % page_size) * slot_floats;
                    FAB_NI_LOOP {
                        kr[k][i] = slot[g * hd + lane + 32 * i];
                        vr[k][i] = slot[kv_dim + g * hd + lane + 32 * i];
                    }
                }
            }
            float sc[G];
            #pragma unroll
            for (int k = 0; k < G; k++) {
                float part = 0.f;
                if (k < cnt) FAB_NI_LOOP part += qr[i] * kr[k][i];
                sc[k] = warp_sum(part) * scale;
            }
            #pragma unroll
            for (int k = 0; k < G; k++) {
                if (k < cnt) {
                    float s = sc[k];
                    float nm = fmaxf(run_max, s);
                    float corr = expf(run_max - nm);
                    float p = expf(s - nm);
                    l = l * corr + p;
                    FAB_NI_LOOP acc[i] = acc[i] * corr + p * vr[k][i];
                    run_max = nm;
                }
            }
            cnt = 0;
        }
        if (done) break;
    }
    if (lane == 0) {
        sm_max[warp] = run_max;
        sm_l[warp] = l;
    }
    FAB_NI_LOOP sm_acc[warp][lane + 32 * i] = acc[i];
    __syncthreads();
    if (tid < hd) {
        float M = -INFINITY;
        for (int w = 0; w < 8; w++) M = fmaxf(M, sm_max[w]);
        float L_tot = 0.f, A = 0.f;
        for (int w = 0; w < 8; w++) {
            float f = sm_l[w] > 0.f ? expf(sm_max[w] - M) : 0.f;
            L_tot += sm_l[w] * f;
            A += sm_acc[w][tid] * f;
        }
        float o = L_tot > 0.f ? A / L_tot : 0.f;
        float gate = qf[(long long)b * 2 * qw + h * 2 * hd + hd + tid];
        attn[(long long)b * qw + h * hd + tid] = o * (1.0f / (1.0f + expf(-gate)));
    }
}
