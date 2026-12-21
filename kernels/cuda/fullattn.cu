// Kernel family: fullattn. Entry points are extern "C" __global__ functions. Semantics: crates/model/src/full_attention.rs.
//
// Pool layout (identical to engrammer_model::full_attention::paged_kv::PagePool, f32):
//   page p starts at pool + p * page_floats, page_floats = n_layers * page_size * slot_floats
//   slot (layer l, slot s) starts at (l * page_size + s) * slot_floats
//   slot fields: K [kv_dim] | V [kv_dim] | IdxRaw [idx_dim] | IdxPool [idx_dim]
// Logical position m lives in page pages[m / page_size], slot m % page_size.
//
// Blocks are 256 threads unless stated. All sums that feed a comparison (indexer scores) use sequential order with
// __fadd_rn/__fmul_rn so that the top-k order matches the CPU reference.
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

// xs[0..D) in shared memory holds the input vector. Replaces it by RMSNorm(xs) * w, then IMRoPE on the first n_rot dims
// at position `pos` (pairs m and m + n_rot/2). Every thread of the block must call this. Ends with a barrier.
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
        xs[m] = (float)(x0 * c - x1 * s);       // each pair is touched by one thread only: in-place is safe
        xs[m + half] = (float)(x0 * s + x1 * c);
    }
    __syncthreads();
}

// Per (token, head): out[t][h][:] = RMSNorm(in[t][h][:]) * w with RoPE at position pos0 + t. D <= 256.
// Used for query heads, indexer query heads and K heads (the output is then copied into the pool by fa_store_kv).
extern "C" __global__ void fa_norm_rope(const float* __restrict__ in, long long in_tstride, long long in_hstride,
                                        const float* __restrict__ w, float* out, long long out_tstride,
                                        long long out_hstride, int D, int n_rot, int pos0, float freq_base, float eps) {
    __shared__ float xs[256];
    __shared__ float red[32];
    int t = blockIdx.x, h = blockIdx.y;
    const float* x = in + t * in_tstride + h * in_hstride;
    for (int d = threadIdx.x; d < D; d += blockDim.x) xs[d] = x[d];
    rms_rope_inplace(xs, w, D, n_rot, (double)(pos0 + t), freq_base, eps, red);
    float* y = out + t * out_tstride + h * out_hstride;
    for (int d = threadIdx.x; d < D; d += blockDim.x) y[d] = xs[d];
}

// Writes K (already normalized and rotated, kn[t][kv_dim]), V (vraw[t][kv_dim]) and the raw indexer key
// (ikraw[t][idx_dim], only if idx_dim > 0) of token t = pos0 + t into the pool. Grid: T blocks.
extern "C" __global__ void fa_store_kv(const float* __restrict__ kn, const float* __restrict__ vraw,
                                       const float* __restrict__ ikraw, float* pool, const u32* __restrict__ pages,
                                       int page_size, long long page_floats, int slot_floats, int layer, int kv_dim,
                                       int idx_dim, int pos0) {
    int t = blockIdx.x;
    int pos = pos0 + t;
    float* slot = pool + (long long)pages[pos / page_size] * page_floats +
                  ((long long)layer * page_size + pos % page_size) * slot_floats;
    for (int i = threadIdx.x; i < kv_dim; i += blockDim.x) {
        slot[i] = kn[t * kv_dim + i];
        slot[kv_dim + i] = vraw[t * kv_dim + i];
    }
    for (int i = threadIdx.x; i < idx_dim; i += blockDim.x) slot[2 * kv_dim + i] = ikraw[t * idx_dim + i];
}

// Pooled indexer keys of the blocks b in [block_lo, block_lo + nb) (grid: nb blocks; block of <= 256 threads).
// Block b covers positions [b*kp, b*kp + kp): mean of their raw keys, RMSNorm with k_norm, RoPE at b*kp, stored in the
// IdxPool field of the slot of its last position.
extern "C" __global__ void fa_pool_keys(float* pool, const u32* __restrict__ pages, int page_size, long long page_floats,
                                        int slot_floats, int layer, int kv_dim, int idx_dim, int kp, int n_rot,
                                        float freq_base, float eps, const float* __restrict__ k_norm, int block_lo) {
    __shared__ float xs[256];
    __shared__ float red[32];
    int first = (block_lo + blockIdx.x) * kp;
    long long lbase = (long long)layer * page_size;
    for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
        float acc = 0.f;
        for (int m = first; m < first + kp; m++) {
            const float* slot = pool + (long long)pages[m / page_size] * page_floats +
                                (lbase + m % page_size) * slot_floats;
            acc += slot[2 * kv_dim + d];   // IdxRaw
        }
        xs[d] = acc * (1.0f / (float)kp);
    }
    rms_rope_inplace(xs, k_norm, idx_dim, n_rot, (double)first, freq_base, eps, red);
    int last = first + kp - 1;
    float* slot = pool + (long long)pages[last / page_size] * page_floats +
                  (lbase + last % page_size) * slot_floats;
    for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) slot[2 * kv_dim + idx_dim + d] = xs[d];
}

// Indexer score of block b for query t (pos = pos0 + t), for the completed blocks b < (pos+1)/kp:
//   scores[t * max_blocks + b] = sum_h relu(dot(iq[t][h], pooled_b)) * idx_scale, sequential order as on the CPU.
// Grid: (T, ceil(max_blocks_needed / blockDim.x)), block 128 threads.
extern "C" __global__ void fa_scores(const float* __restrict__ iq, const float* __restrict__ pool,
                                     const u32* __restrict__ pages, int page_size, long long page_floats, int slot_floats,
                                     int layer, int kv_dim, int idx_dim, int idx_heads, int kp, int pos0,
                                     int max_blocks, float idx_scale, float* scores) {
    int t = blockIdx.x;
    int pos = pos0 + t;
    int nd = (pos + 1) / kp;
    int b = blockIdx.y * blockDim.x + threadIdx.x;
    if (b >= nd) return;
    int last = b * kp + kp - 1;
    const float* pooled = pool + (long long)pages[last / page_size] * page_floats +
                          ((long long)layer * page_size + last % page_size) * slot_floats + 2 * kv_dim + idx_dim;
    float score = 0.f;
    for (int h = 0; h < idx_heads; h++) {
        const float* q = iq + ((long long)t * idx_heads + h) * idx_dim;
        float dot = 0.f;
        for (int d = 0; d < idx_dim; d++) dot = __fadd_rn(dot, __fmul_rn(q[d], pooled[d]));
        score = __fadd_rn(score, __fmul_rn(fmaxf(dot, 0.f), idx_scale));
    }
    scores[(long long)t * max_blocks + b] = score;
}

// Order-preserving 32-bit key: fa_key(a) > fa_key(b) iff a > b (IEEE, -0 == +0). Only used for non-NaN scores.
__device__ __forceinline__ unsigned fa_key(float f) {
    if (f == 0.f) f = 0.f;
    unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Top-`budget` selection per query t among its nd = (pos+1)/kp completed blocks, by score descending, ties to the lower
// block index (the CPU order). If nd <= budget every block is kept. mask[t * max_blocks + b] = 1 for kept blocks.
// The rank rule of the previous kernel (rank(b) = #{c: s_c > s_b or (s_c == s_b and c < b)}, kept iff rank < budget)
// is kept exactly, including NaN (a NaN score is always kept and is not counted by the others), in O(nd) per query:
//   1. radix select (4 passes of 8 bits over fa_key) finds the budget-th largest key T among the non-NaN scores and the
//      number E of keys equal to T that are still needed;
//   2. every block with key > T is kept; the first E blocks with key == T (ascending index) are kept, via a block scan.
// Grid: T blocks, 256 threads (blockDim.x must be 256).
extern "C" __global__ void fa_select(const float* __restrict__ scores, u8* mask, int max_blocks, int pos0, int kp,
                                     int budget) {
    __shared__ unsigned hist[256];
    __shared__ unsigned s_digit, s_rem, s_cnt;
    __shared__ unsigned wsum[8];
    int t = blockIdx.x, tid = threadIdx.x;
    int nd = (pos0 + t + 1) / kp;
    const float* s = scores + (long long)t * max_blocks;
    u8* mk = mask + (long long)t * max_blocks;
    if (nd <= budget) {
        for (int b = tid; b < nd; b += blockDim.x) mk[b] = 1;
        return;
    }
    if (budget <= 0) {
        for (int b = tid; b < nd; b += blockDim.x) mk[b] = 0;
        return;
    }
    // number of non-NaN scores
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    unsigned lc = 0;
    for (int b = tid; b < nd; b += blockDim.x) lc += (s[b] == s[b]) ? 1u : 0u;
    atomicAdd(&s_cnt, lc);
    __syncthreads();
    unsigned n_valid = s_cnt;
    if ((unsigned)budget >= n_valid) {   // every non-NaN block has rank < n_valid <= budget; NaN blocks are kept
        for (int b = tid; b < nd; b += blockDim.x) mk[b] = 1;
        return;
    }
    // 1. radix select of the budget-th largest key among the non-NaN scores
    unsigned prefix = 0, pmask = 0, rem = (unsigned)budget;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int b = tid; b < nd; b += blockDim.x) {
            float v = s[b];
            if (v != v) continue;
            unsigned k = fa_key(v);
            if ((k & pmask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int d = 255;
            unsigned r = rem;
            while (d > 0 && hist[d] < r) { r -= hist[d]; d--; }
            s_digit = (unsigned)d;
            s_rem = r;
        }
        __syncthreads();
        prefix |= s_digit << shift;
        pmask |= 0xFFu << shift;
        rem = s_rem;
        __syncthreads();
    }
    // now: T = prefix; rem = number of keys equal to T that are kept (ascending index)
    const unsigned T = prefix, E = rem;
    // 2. keep key > T; keep the first E blocks with key == T in index order; NaN blocks are kept
    const int lane = tid & 31, w = tid >> 5, nw = blockDim.x >> 5;
    unsigned run = 0;
    for (int base = 0; base < nd; base += blockDim.x) {
        int b = base + tid;
        float v = (b < nd) ? s[b] : 0.f;
        bool isnan_b = (b < nd) && (v != v);
        bool valid = (b < nd) && !isnan_b;
        unsigned eq = (valid && fa_key(v) == T) ? 1u : 0u;
        bool gt = valid && fa_key(v) > T;
        unsigned x = eq;
        for (int o = 1; o < 32; o <<= 1) {
            unsigned y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        if (lane == 31) wsum[w] = x;
        __syncthreads();
        unsigned woff = 0, ctot = 0;
        for (int i = 0; i < nw; i++) {
            if (i < w) woff += wsum[i];
            ctot += wsum[i];
        }
        unsigned excl = x - eq + woff;          // number of key == T blocks before b (global, within this call)
        if (b < nd) mk[b] = (gt || isnan_b || (eq && run + excl < E)) ? 1 : 0;
        run += ctot;
        __syncthreads();
    }
}

// Attention for (token t, query head h), thread d owns output dim d (block = hd threads).
// Keys: every position m <= pos; for kp > 0 only those in a kept block (mask) or in the tail [tail_lo, pos].
// Online softmax over the selected keys; then attn[t][h][d] = out * sigmoid(gate), gate = qf[t][h*2hd + hd + d].
// q: normalized, rotated queries [T][n_head][hd]. qf: raw attn_q output [T][n_head][2*hd].
// One key of the online softmax (thread d owns dim d). Same arithmetic as the per-key step of the previous kernel.
__device__ __forceinline__ void fa_online(float qd, const float* kk, const float* vv, float scale, int tid, float* red,
                                          float& run_max, float& l, float& acc) {
    float s = block_sum(qd * kk[tid], red) * scale;
    float newmax = fmaxf(run_max, s);
    float corr = expf(run_max - newmax);
    float p = expf(s - newmax);
    l = l * corr + p;
    acc = acc * corr + p * vv[tid];
    run_max = newmax;
}

// Keys of the query: with kp > 0, the positions of the blocks b < nd with mask[t][b] = 1 (block b = [b*kp, b*kp+kp)),
// then the tail [tail_lo, pos]. The keys are visited in ascending position order, as before, so the sum order is the
// same. The selected blocks are found 256 blocks at a time: a ballot compacts the chunk's selected ids into shared
// memory, so the cost is O(selected keys) plus one coalesced mask read per 256 blocks instead of a serial mask load per
// position. kp == 0: every position 0..pos. blockDim.x must be a multiple of 32 and <= 1024.
extern "C" __global__ void fa_attn(const float* __restrict__ q, const float* __restrict__ qf,
                                   const float* __restrict__ pool, const u32* __restrict__ pages,
                                   const u8* __restrict__ mask, float* attn, int page_size, long long page_floats,
                                   int slot_floats, int layer, int n_head, int n_head_kv, int hd, int kv_dim, int kp,
                                   int pos0, int max_blocks, float scale) {
    __shared__ float red[32];
    __shared__ int sel[1024];
    __shared__ int wcnt[32];
    int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    int pos = pos0 + t;
    int g = h / (n_head / n_head_kv);
    float qd = q[((long long)t * n_head + h) * hd + tid];
    int nd = kp > 0 ? (pos + 1) / kp : 0;
    int tail_lo = (kp > 0 && (pos + 1) % kp != 0) ? (pos / kp) * kp : pos + 1;
    float run_max = -INFINITY, l = 0.f, acc = 0.f;
    long long lbase = (long long)layer * page_size;
    if (kp > 0) {
        const u8* mk = mask + (long long)t * max_blocks;
        int lane = tid & 31, w = tid >> 5, nw = blockDim.x >> 5;
        for (int base = 0; base < nd; base += blockDim.x) {
            int b = base + tid;
            int f = (b < nd && mk[b]) ? 1 : 0;
            unsigned bal = __ballot_sync(0xffffffffu, f);
            if (lane == 0) wcnt[w] = __popc(bal);
            __syncthreads();
            int off = 0, total = 0;
            for (int i = 0; i < nw; i++) {
                if (i < w) off += wcnt[i];
                total += wcnt[i];
            }
            if (f) sel[off + __popc(bal & ((1u << lane) - 1u))] = b;
            __syncthreads();
            for (int k = 0; k < total; k++) {
                int bb = sel[k];
                for (int j = 0; j < kp; j++) {
                    int m = bb * kp + j;
                    const float* slot = pool + (long long)pages[m / page_size] * page_floats +
                                        (lbase + m % page_size) * slot_floats;
                    fa_online(qd, slot + g * hd, slot + kv_dim + g * hd, scale, tid, red, run_max, l, acc);
                }
            }
            __syncthreads();
        }
        for (int m = tail_lo; m <= pos; m++) {
            const float* slot = pool + (long long)pages[m / page_size] * page_floats +
                                (lbase + m % page_size) * slot_floats;
            fa_online(qd, slot + g * hd, slot + kv_dim + g * hd, scale, tid, red, run_max, l, acc);
        }
    } else {
        for (int m = 0; m <= pos; m++) {
            const float* slot = pool + (long long)pages[m / page_size] * page_floats +
                                (lbase + m % page_size) * slot_floats;
            fa_online(qd, slot + g * hd, slot + kv_dim + g * hd, scale, tid, red, run_max, l, acc);
        }
    }
    float o = acc / l;
    float gate = qf[(long long)t * n_head * 2 * hd + h * 2 * hd + hd + tid];
    attn[((long long)t * n_head + h) * hd + tid] = o * (1.0f / (1.0f + expf(-gate)));
}

// ---------------------------------------------------------------------------------------------------------------------
// Residency hook (C5). Used only when a PageTable carries a ResidencyHook (crates/gpu/src/fullattn.rs); the kernels
// above are unchanged, so the default path and prefill.rs are not affected.
//
// The indexer keys of every completed block are kept in a shadow array that is never paged:
//   shadow_l[b * idx_dim + d] = IdxPool of block b (layer l). fa_shadow_copy fills it from the pool; fa_scores_sh
//   scores from it, so a block whose page is not resident can still be scored and selected.
// fa_hook turns the selection (sel, from fa_select) into the attention mask (amask): a selected block is attended only
// if its logical page is resident. Statistics per logical page, accumulated over the layers of one step:
//   cnt[j]  number of selected blocks in page j, miss[j] selected blocks in a non-resident page, mass[j] sum of scores.

// Copies the pooled key of blocks [block_lo, block_lo + nb) (grid: nb blocks, 128 threads) into shadow_l (the layer's
// shadow, already offset by the caller).
extern "C" __global__ void fa_shadow_copy(const float* __restrict__ pool, const u32* __restrict__ pages, int page_size,
                                          long long page_floats, int slot_floats, int layer, int kv_dim, int idx_dim,
                                          int kp, int block_lo, float* __restrict__ shadow_l) {
    int b = block_lo + blockIdx.x;
    int last = b * kp + kp - 1;
    const float* src = pool + (long long)pages[last / page_size] * page_floats +
                       ((long long)layer * page_size + last % page_size) * slot_floats + 2 * kv_dim + idx_dim;
    float* dst = shadow_l + (long long)b * idx_dim;
    for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) dst[d] = src[d];
}

// Same arithmetic as fa_scores; the pooled key comes from the shadow (shadow_l[b * idx_dim]).
extern "C" __global__ void fa_scores_sh(const float* __restrict__ iq, const float* __restrict__ shadow_l, int idx_dim,
                                        int idx_heads, int kp, int pos0, int max_blocks, float idx_scale,
                                        float* scores) {
    int t = blockIdx.x;
    int pos = pos0 + t;
    int nd = (pos + 1) / kp;
    int b = blockIdx.y * blockDim.x + threadIdx.x;
    if (b >= nd) return;
    const float* pooled = shadow_l + (long long)b * idx_dim;
    float score = 0.f;
    for (int h = 0; h < idx_heads; h++) {
        const float* q = iq + ((long long)t * idx_heads + h) * idx_dim;
        float dot = 0.f;
        for (int d = 0; d < idx_dim; d++) dot = __fadd_rn(dot, __fmul_rn(q[d], pooled[d]));
        score = __fadd_rn(score, __fmul_rn(fmaxf(dot, 0.f), idx_scale));
    }
    scores[(long long)t * max_blocks + b] = score;
}

// For query t (grid: T blocks, 256 threads), over its nd completed blocks:
//   sel[t][b] = 1 (selected by fa_select): amask[t][b] = res[page(b)]; if the page is not resident, miss[page]++.
//   cnt[page]++ and mass[page] += scores[t][b] for every selected block.
// page(b) = (b * kp) / page_size (logical page). Blocks not selected get amask 0. Stats use atomics (order of the sums
// may vary; they never feed the attention output).
extern "C" __global__ void fa_hook(const u8* __restrict__ sel, const float* __restrict__ scores,
                                   const u8* __restrict__ res, u8* amask, unsigned int* cnt, unsigned int* miss,
                                   float* mass, int max_blocks, int pos0, int kp, int page_size) {
    int t = blockIdx.x;
    int pos = pos0 + t;
    int nd = (pos + 1) / kp;
    const u8* s = sel + (long long)t * max_blocks;
    u8* am = amask + (long long)t * max_blocks;
    const float* sc = scores + (long long)t * max_blocks;
    for (int b = threadIdx.x; b < nd; b += blockDim.x) {
        int j = (b * kp) / page_size;
        if (!s[b]) { am[b] = 0; continue; }
        atomicAdd(&cnt[j], 1u);
        atomicAdd(&mass[j], sc[b]);
        if (res[j]) {
            am[b] = 1;
        } else {
            am[b] = 0;
            atomicAdd(&miss[j], 1u);
        }
    }
}
