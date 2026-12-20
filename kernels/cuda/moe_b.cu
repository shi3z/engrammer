// Kernel family: moe_b. Batched routed MoE for B <= 64 tokens (Qwen4-35B-A3B), device-side grouping.
//
// Pipeline per call (one stream, no host readback):
//   mb_f32_rows     router logits [B, 256] (each router row read once, dotted with all B tokens)
//   moe_route_top8  (module moe) softmax + top-8 per token -> ids [B, 8], wts [B, 8]
//   mb_group        pairs p = token * 8 + slot grouped by expert: counts[256], offs[257], list[np], uniq[nuniq]
//   mb_ptab         pair-level device address table tab[p * 3 + proj] (resident layers; the cache writes it otherwise)
//   mb_gu_f32 /     gate+up with SwiGLU epilogue -> hid[p, ff]; experts with count <= th use the f32 GEMV path
//   mb_gu_mma       (weight row read once per expert and dotted with each of its tokens; registers), experts with
//                   count > th use the f16 tensor-core path (mma.sync m16n8k16, f32 accumulators)
//   mb_down_f32 /   down projection -> dn[p, d]; same split on th
//   mb_down_mma
//   shared expert  Q8_0 rows (mb_q8_rows, each row read once for all B tokens), sigmoid gate (mb_f32_rows, rows = 1)
//   moe_combine     (module moe) out[t] = sum_k w[t, k] * dn[t * 8 + k] + sigmoid(gate_t) * shared_t
//
// Each expert is handled by one block row (blockIdx.y = index into uniq[]). The f32 and f16 paths are chosen per
// expert on the device: count <= th -> f32, else f16 (th = 64 forces f32, th = 0 forces f16).
//
// The f32 GEMV path uses the same block dot functions and warp reduction as moe_gemv_*_ptr in moe.cu, so for
// experts with the same input and weight bytes it reproduces the per-pair path bit for bit.
//
// Expert base addresses come from the pair table tab (u64 [np * 3]): the expert of a group is read at tab[p0 * 3 + proj]
// for its first pair p0, so the resident and the cache-slot layouts use the same kernels.
#include "moe.cu"   // dot_q4k / dot_q5k / dot_q6k, warp_sum, f16, ld16, and (via gemm.cu) gg_dequant8 / gg_mma / gg_ldsm_*

#define MB_MAXB 512
#define MB_NP 4096         // pairs per call (MB_MAXB * 8)
#define MB_ROWS 8          // rows per block of the f32 path and of mb_*_rows (one warp per row)
#define MB_MT 64           // rows per block of the mma path (4 warps x m16)
#define MB_KC 64           // K values per mma chunk
#define MB_NPM 64          // pairs per mma tile (an expert with more pairs runs one pass per tile of MB_NPM)
#define MB_LD 72           // smem row stride (halves) of the mma tiles

__device__ __forceinline__ int mb_bb(int kind) { return kind == 0 ? 144 : (kind == 1 ? 176 : 210); }

// Dense f32 rows: Y[b, r] = dot(W[r], X[b]) for r < rows, b < B. Grid (rows / 8, B): block y = token b, one warp per row,
// so every row is read once per token from L2/L1 by a separate block (no serial loop over tokens). K multiple of 128.
extern "C" __global__ void mb_f32_rows(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
                                       int rows, int K, int B) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * MB_ROWS + (threadIdx.x >> 5);
    const int b = blockIdx.y;
    if (r >= rows || b >= B) return;
    const float* w = W + (size_t)r * K;
    const float* x = X + (size_t)b * K;
    float acc = 0.f;
    #pragma unroll 4
    for (int k = lane * 4; k < K; k += 128) {
        const float4 wv = *reinterpret_cast<const float4*>(w + k);
        const float4 xv = *reinterpret_cast<const float4*>(x + k);
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) Y[(size_t)b * rows + r] = acc;
}

// Dense Q8_0 rows, same contract as mb_f32_rows (K multiple of 32; dot as dot_q8_0 in gemv_quant.cu).
__device__ __forceinline__ float mb_dot_q8(const uint8_t* __restrict__ wr, const float* x, int nb, int lane) {
    const int g = lane >> 3, j = lane & 7;
    float acc = 0.f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int b = b0 + g;
        if (b < nb) {
            const uint8_t* blk = wr + b * 34;
            const float d = f16(blk);
            const uint32_t h0 = ld16(blk + 2 + 4 * j), h1 = ld16(blk + 4 + 4 * j);
            const float4 xv = *reinterpret_cast<const float4*>(x + b * 32 + 4 * j);
            const float s = (float)(int8_t)(h0 & 0xff) * xv.x + (float)(int8_t)(h0 >> 8) * xv.y
                          + (float)(int8_t)(h1 & 0xff) * xv.z + (float)(int8_t)(h1 >> 8) * xv.w;
            acc += d * s;
        }
    }
    return acc;
}

// Dense Q8_0 rows, same contract as mb_f32_rows (grid (rows / 8, B), K multiple of 32; dot as dot_q8_0 in gemv_quant.cu).
extern "C" __global__ void mb_q8_rows(const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
                                      int rows, int K, int B) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * MB_ROWS + (threadIdx.x >> 5);
    const int b = blockIdx.y;
    if (r >= rows || b >= B) return;
    const int nb = K / 32;
    const uint8_t* wr = W + (size_t)r * nb * 34;
    float acc = mb_dot_q8(wr, X + (size_t)b * K, nb, lane);
    acc = warp_sum(acc);
    if (lane == 0) Y[(size_t)b * rows + r] = acc;
}

// Expert groups from the top-8 ids of np pairs (one block, 256 threads, np <= MB_NP).
// counts[e], offs[e] (exclusive prefix over experts), offs[256] = np, list[offs[e] .. +counts[e]) = pairs with id e
// (order within an expert unspecified: outputs are per pair, so the result does not depend on it), uniq[0..nuniq) =
// experts with count > 0 in ascending order, *nuniq = their number.
extern "C" __global__ void mb_group(const int* __restrict__ ids, int np, int* __restrict__ counts, int* __restrict__ offs,
                                    int* __restrict__ list, int* __restrict__ uniq, int* __restrict__ nuniq,
                                    int* __restrict__ rank) {
    __shared__ int cnt[256];
    __shared__ int scan[256];
    __shared__ int fl[256];
    __shared__ int pos[MB_NP];
    const int tid = threadIdx.x;
    cnt[tid] = 0;
    __syncthreads();
    for (int p = tid; p < np; p += 256) pos[p] = atomicAdd(&cnt[ids[p]], 1);
    __syncthreads();
    const int v = cnt[tid];
    scan[tid] = v;
    fl[tid] = v > 0;
    __syncthreads();
    for (int s = 1; s < 256; s <<= 1) {
        const int t = tid >= s ? scan[tid - s] : 0;
        const int tf = tid >= s ? fl[tid - s] : 0;
        __syncthreads();
        scan[tid] += t;
        fl[tid] += tf;
        __syncthreads();
    }
    counts[tid] = v;
    offs[tid] = scan[tid] - v;
    if (v > 0) {
        uniq[fl[tid] - 1] = tid;
        rank[tid] = fl[tid] - 1;
    }
    if (tid == 255) {
        offs[256] = np;
        *nuniq = fl[255];
    }
    __syncthreads();
    for (int p = tid; p < np; p += 256) {
        const int e = ids[p];
        list[offs[e] + pos[p]] = p;
    }
}

// Ids of one wave for ExpertCache::issue: wave = uniq indices [u_base, u_base + S). Pairs of other experts get a pad
// expert: uniq[u_base] (the wave's first expert) or, for an empty wave, uniq[last non-empty wave base]. The pad is
// fetched at most once (it is a miss only before its first wave-expert pair) and never evicts anything in an empty wave.
extern "C" __global__ void mb_wave_ids(const int* __restrict__ ids, int np, const int* __restrict__ rank,
                                       const int* __restrict__ uniq, const int* __restrict__ nuniq, int S, int u_base,
                                       int* __restrict__ ids_w) {
    const int nu = *nuniq;
    const int last_base = ((nu - 1) / S) * S;
    const int pad = uniq[min(u_base, last_base)];
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < np; p += gridDim.x * blockDim.x) {
        const int e = ids[p];
        const int r = rank[e];
        ids_w[p] = (r >= u_base && r < u_base + S) ? e : pad;
    }
}

// Pair table for resident (or host-mapped without cache) experts: tab[p * 3 + q] = base_q + ids[p] * eb_q.
extern "C" __global__ void mb_ptab(const int* __restrict__ ids, int np, unsigned long long b0, unsigned long long b1,
                                   unsigned long long b2, unsigned long long e0, unsigned long long e1,
                                   unsigned long long e2, unsigned long long* __restrict__ tab) {
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < np; p += gridDim.x * blockDim.x) {
        const unsigned long long e = (unsigned long long)ids[p];
        tab[p * 3 + 0] = b0 + e * e0;
        tab[p * 3 + 1] = b1 + e * e1;
        tab[p * 3 + 2] = b2 + e * e2;
    }
}

// Small-token (f32) path. Block = 8 warps and MB_ROWS (8) rows of one expert. The block's weight bytes of each matrix
// (8 rows = one contiguous span of 8 * nb * bb bytes; 8 * bb is a multiple of 16, so the span is 16-byte aligned) are
// copied to shared memory with coalesced 16-byte loads, all loads issued before any use. Warp w dots row w, read from
// shared memory, with every token of the expert at once (the per-token sums are in registers, so each block of the row
// is decoded once for all tokens). The tokens' input vectors are staged in shared memory in chunks of NTC tokens and
// shared by the 8 warps. The per-lane arithmetic and the warp reduction are those of moe.cu's dot_q*k, so each token's
// sum is accumulated in the same order as in the per-pair path. Rows must be a multiple of MB_ROWS (2048, 512 here).
#define MB_XS_BYTES 24576  // shared bytes of the input chunk: ntc = min(4, MB_XS_BYTES / (4 K)) tokens per chunk (K = 2048: 3)
#define MB_GU_TILES 1      // 8-row tiles per block of the gate/up f32 kernel (grid x = ff / (8 * tiles))
#define MB_DN_TILES 4      // same for the down kernel (grid x = d / (8 * tiles))

__device__ __forceinline__ void mbs_dot(int kind, const uint8_t* wr, const float* const* xt, int nt, int nb, int lane,
                                         float* acc) {
    if (kind == 0) {
        const int c = lane >> 3, l0 = 4 * (lane & 7);
        #pragma unroll 4
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wr + b * 144;
            const float d = f16(blk), dmin = f16(blk + 2);
            uint8_t sc0, m0, sc1, m1;
            scale_min_k4(2 * c, blk + 4, &sc0, &m0);
            scale_min_k4(2 * c + 1, blk + 4, &sc1, &m1);
            const float d0 = d * sc0, mn0 = dmin * m0, d1 = d * sc1, mn1 = dmin * m1;
            const uint32_t w = ld32(blk + 16 + 4 * lane);
            #pragma unroll
            for (int tk = 0; tk < 4; ++tk) {
                if (tk < nt) {
                    const float* xb = xt[tk] + b * 256 + 64 * c + l0;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int byte = (w >> (8 * j)) & 0xff;
                        acc[tk] += (d0 * (byte & 0xf) - mn0) * xb[j];
                        acc[tk] += (d1 * (byte >> 4) - mn1) * xb[32 + j];
                    }
                }
            }
        }
    } else if (kind == 1) {
        const int c = lane >> 3, l0 = 4 * (lane & 7);
        #pragma unroll 4
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wr + b * 176;
            const float d = f16(blk), dmin = f16(blk + 2);
            uint8_t sc0, m0, sc1, m1;
            scale_min_k4(2 * c, blk + 4, &sc0, &m0);
            scale_min_k4(2 * c + 1, blk + 4, &sc1, &m1);
            const float d0 = d * sc0, mn0 = dmin * m0, d1 = d * sc1, mn1 = dmin * m1;
            const uint32_t w = ld32(blk + 48 + 4 * lane);
            const uint32_t hw = ld32(blk + 16 + 4 * (lane & 7));
            #pragma unroll
            for (int tk = 0; tk < 4; ++tk) {
                if (tk < nt) {
                    const float* xb = xt[tk] + b * 256 + 64 * c + l0;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int byte = (w >> (8 * j)) & 0xff;
                        const int hb = (hw >> (8 * j)) & 0xff;
                        const int lo = (byte & 0xf) + (((hb >> (2 * c)) & 1) ? 16 : 0);
                        const int hi = (byte >> 4) + (((hb >> (2 * c + 1)) & 1) ? 16 : 0);
                        acc[tk] += (d0 * lo - mn0) * xb[j];
                        acc[tk] += (d1 * hi - mn1) * xb[32 + j];
                    }
                }
            }
        }
    } else {
        const int hsc = lane >> 4;
        #pragma unroll 4
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wr + b * 210;
            const float d = f16(blk + 208);
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t P = blk[h * 64 + lane], Q = blk[h * 64 + 32 + lane], H = blk[128 + h * 32 + lane];
                #pragma unroll
                for (int qq = 0; qq < 4; ++qq) {
                    const uint8_t src = (qq & 1) ? Q : P;
                    const int nib = (qq >> 1) ? (src >> 4) : (src & 0xf);
                    const int q = (nib | (((H >> (2 * qq)) & 3) << 4)) - 32;
                    const float dsc = d * sc[h * 8 + 2 * qq + hsc];
                    #pragma unroll
                    for (int tk = 0; tk < 4; ++tk)
                        if (tk < nt) acc[tk] += dsc * q * xt[tk][b * 256 + h * 128 + qq * 32 + lane];
                }
            }
        }
    }
}

__device__ __forceinline__ int mbs_span(int kind, int K) { return MB_ROWS * (K / 256) * mb_bb(kind); }

__device__ __forceinline__ void mbs_cp16(void* dst, const void* src) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
}

// Stages the 8 rows of one tile of one matrix: row r of the tile is `seg` bytes at src + r * row_stride (the part of the
// row this split covers) and lands at dst + r * seg. row_stride == seg (ks = 1, the whole row): one contiguous copy, as
// before. Split parts: 16-byte copies per row when seg is a multiple of 16 (Q4_K, Q5_K); byte copies otherwise (Q6_K
// superblocks are 210 bytes, so their rows are not 16-byte aligned).
__device__ __forceinline__ void mbs_tile_copy(uint8_t* dst, const uint8_t* src, int seg, int row_stride, int tid) {
    if (row_stride == seg) {
        for (int i = tid; i < 8 * seg / 16; i += 256) mbs_cp16(dst + 16 * i, src + 16 * i);
    } else if (seg % 16 == 0) {
        const int c16 = seg / 16;
        for (int i = tid; i < 8 * c16; i += 256) {
            const int r = i / c16, c = i - r * c16;
            mbs_cp16(dst + r * seg + 16 * c, src + (size_t)r * row_stride + 16 * c);
        }
    } else {
        for (int i = tid; i < 8 * seg; i += 256) {
            const int r = i / seg, c = i - r * seg;
            dst[i] = src[(size_t)r * row_stride + c];
        }
    }
}

// Block = 8 warps and TILES tiles of 8 rows of one expert (rows [blockIdx.x * 8 * TILES, +8 * TILES)). All the block's
// weight bytes go to shared memory with cp.async at once (16 bytes per copy), and so does the first chunk of the
// expert's tokens (ntc tokens per chunk; a later chunk is copied when reached). Each warp dots its row with every token of the chunk, the sums in
// registers. NMAT = 2: gate (proj 0,
// kind k0) and up (proj 1, kind k1) with the SwiGLU epilogue; NMAT = 1: down (proj 2, kind k0), raw output.
// IN_DIV: pair p reads input row p / IN_DIV. Rows must be a multiple of 8 * TILES. Shared bytes: 2 * (span0 + span1).
template <int IN_DIV, int NMAT, int TILES>
__device__ __forceinline__ void mb_gemv_f32(const unsigned long long* __restrict__ tab, int proj, const float* __restrict__ in,
                                            float* __restrict__ out, const int* __restrict__ counts,
                                            const int* __restrict__ offs, const int* __restrict__ list,
                                            const int* __restrict__ uniq, const int* __restrict__ nuniq, int rows, int K,
                                            int th, int k0, int k1, int u_base, float* __restrict__ out2, size_t zstride) {
    extern __shared__ __align__(16) uint8_t mbs_raw[];
    const int u = u_base + blockIdx.y;
    if (u >= *nuniq) return;
    const int e = uniq[u];
    const int ne = counts[e];
    if (ne > th) return;
    const int off = offs[e];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // split-K (grid z = ks parts of K): part z covers K in [kbeg, kbeg + Kp). ks = 1: Kp = K, kbeg = 0.
    const int ks = gridDim.z, Kp = K / ks, kbeg = blockIdx.z * Kp;
    const int nbf = K / 256;   // superblocks per weight row (row stride)
    const int nb = Kp / 256;   // superblocks of this part
    const int p0 = list[off];
    const uint8_t* Wm0 = (const uint8_t*)tab[p0 * 3 + proj];
    const uint8_t* Wm1 = NMAT == 2 ? (const uint8_t*)tab[p0 * 3 + proj + 1] : Wm0;
    const int span0 = mbs_span(k0, Kp);
    const int span1 = NMAT == 2 ? mbs_span(k1, Kp) : 0;
    const int buf = span0 + span1;   // bytes of one weight tile (both matrices)
    const int row_base = blockIdx.x * MB_ROWS * TILES;

    // shared layout: TILES weight tiles (each: matrix 0 span, matrix 1 span), then the input chunk of ntc tokens
    float* xs = reinterpret_cast<float*>(mbs_raw + TILES * buf);
    int ntc = MB_XS_BYTES / (4 * Kp);
    if (ntc > 4) ntc = 4;
    if (ntc < 1) ntc = 1;
    const int q4 = Kp / 4;  // 16-byte units per input row of this part

    // 1. every weight tile of the block and the first input chunk in flight at once (cp.async), one wait
    for (int t = 0; t < TILES; ++t) {
        const uint8_t* s0 = Wm0 + (size_t)(row_base + t * MB_ROWS) * nbf * mb_bb(k0) + (size_t)(kbeg / 256) * mb_bb(k0);
        uint8_t* d0 = mbs_raw + t * buf;
        mbs_tile_copy(d0, s0, nb * mb_bb(k0), nbf * mb_bb(k0), tid);
        if (NMAT == 2) {
            const uint8_t* s1 = Wm1 + (size_t)(row_base + t * MB_ROWS) * nbf * mb_bb(k1) + (size_t)(kbeg / 256) * mb_bb(k1);
            mbs_tile_copy(d0 + span0, s1, nb * mb_bb(k1), nbf * mb_bb(k1), tid);
        }
    }
    for (int c0 = 0; c0 < ne; c0 += ntc) {
        const int nt = min(ntc, ne - c0);
        if (c0 > 0) {
            // 2. the next input chunk (the previous chunk's readers are done: sync at the end of the loop)
            for (int i = tid; i < nt * q4; i += 256) {
                const int j = i / q4, k4 = i - j * q4;
                const int p = list[off + c0 + j];
                mbs_cp16(xs + j * Kp + 4 * k4, in + (size_t)(p / IN_DIV) * K + kbeg + 4 * k4);
            }
        }
        if (c0 == 0) {
            for (int i = tid; i < nt * q4; i += 256) {
                const int j = i / q4, k4 = i - j * q4;
                const int p = list[off + c0 + j];
                mbs_cp16(xs + j * Kp + 4 * k4, in + (size_t)(p / IN_DIV) * K + kbeg + 4 * k4);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();
        const float* xt[4];
        #pragma unroll
        for (int tk = 0; tk < 4; ++tk) xt[tk] = xs + (tk < nt ? tk : 0) * Kp;
        // 3. each tile: one row of each matrix per warp, all tokens of the chunk, sums in registers
        #pragma unroll 1
        for (int t = 0; t < TILES; ++t) {
            const uint8_t* w0 = mbs_raw + t * buf + warp * nb * mb_bb(k0);
            const uint8_t* w1 = mbs_raw + t * buf + span0 + warp * nb * mb_bb(k1);
            const int row = row_base + t * MB_ROWS + warp;
            float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f};
            mbs_dot(k0, w0, xt, nt, nb, lane, a0);
            if (NMAT == 2) mbs_dot(k1, w1, xt, nt, nb, lane, a1);
            #pragma unroll
            for (int tk = 0; tk < 4; ++tk) {
                if (tk < nt) {
                    const float v0 = warp_sum(a0[tk]);
                    const size_t po = (size_t)blockIdx.z * zstride + (size_t)list[off + c0 + tk] * rows + row;
                    if (NMAT == 2) {
                        const float v1 = warp_sum(a1[tk]);
                        if (lane == 0) {
                            if (ks == 1) out[po] = v0 / (1.0f + expf(-v0)) * v1;   // fused SwiGLU
                            else { out[po] = v0; out2[po] = v1; }                  // raw partials, see mb_gu_sum
                        }
                    } else {
                        if (lane == 0) out[po] = v0;
                    }
                }
            }
        }
        __syncthreads();   // xs is overwritten by the next chunk
    }
}

extern "C" __global__ void mb_gu_f32(const unsigned long long* __restrict__ tab, const float* __restrict__ X,
                                     float* __restrict__ hid, const int* __restrict__ counts, const int* __restrict__ offs,
                                     const int* __restrict__ list, const int* __restrict__ uniq,
                                     const int* __restrict__ nuniq, int rows, int K, int th, int kg, int ku, int u_base,
                                     float* __restrict__ hid2, unsigned long long zstride) {
    mb_gemv_f32<8, 2, MB_GU_TILES>(tab, 0, X, hid, counts, offs, list, uniq, nuniq, rows, K, th, kg, ku, u_base, hid2, zstride);
}

extern "C" __global__ void mb_down_f32(const unsigned long long* __restrict__ tab, const float* __restrict__ hid,
                                       float* __restrict__ dn, const int* __restrict__ counts, const int* __restrict__ offs,
                                       const int* __restrict__ list, const int* __restrict__ uniq,
                                       const int* __restrict__ nuniq, int rows, int K, int th, int kd, int u_base,
                                       unsigned long long zstride) {
    mb_gemv_f32<1, 1, MB_DN_TILES>(tab, 2, hid, dn, counts, offs, list, uniq, nuniq, rows, K, th, kd, 0, u_base, dn, zstride);
}


// Tensor-core path for experts with count > th (hi/lo split, near-f32 accuracy). Block = 128 threads (4 warps x 16 rows),
// 64 rows of one expert. Per superblock (256 K) the block's 64 weight rows of each matrix are staged in shared memory (raw
// bytes, coalesced loads); per K chunk of MB_KS = 16 the staged bytes are dequantised to f32 and the pairs' inputs are
// read as f32, and each is split into hi = f16(v) and lo = f16(v - hi) (As_h / As_l, Xs_h / Xs_l). mma.sync m16n8k16 then
// takes three products per tile, hi*hi + hi*lo + lo*hi, accumulated in f32 registers (the lo*lo term is ~2^-22 relative).
// Accumulation runs in ascending K. NMAT = 2 fuses gate and up with the SwiGLU epilogue.
#define MB_KS 16     // K per chunk of the tensor-core path (one k16 step)
#define MB_LD2 24    // smem row stride (halves) of the As / Xs tiles: 48 bytes, conflict-free ldmatrix
// hi = f16(v), lo = f16((v - hi) * MB_LO_SCALE) for 8 values, packed as two uint4 (8 halves each). The residual is
// scaled up so that it stays in the f16 normal range (unscaled, it falls into the subnormals for |v| of about 1e-3 and
// loses most of its bits); the cross-term accumulator is divided by MB_LO_SCALE once at the end.
#define MB_LO_SCALE 4096.0f
__device__ __forceinline__ void mb_split8(const float* v, uint4& hi, uint4& lo) {
    __half2 h[4], l[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        h[i] = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
        const float2 hf = __half22float2(h[i]);
        l[i] = __floats2half2_rn((v[2 * i] - hf.x) * MB_LO_SCALE, (v[2 * i + 1] - hf.y) * MB_LO_SCALE);
    }
    hi = *reinterpret_cast<uint4*>(h);
    lo = *reinterpret_cast<uint4*>(l);
}

template <int IN_DIV, int NMAT>
__device__ __forceinline__ void mb_gemm_mma(const unsigned long long* __restrict__ tab, int proj, const float* __restrict__ in,
                                            float* __restrict__ out, const int* __restrict__ counts,
                                            const int* __restrict__ offs, const int* __restrict__ list,
                                            const int* __restrict__ uniq, const int* __restrict__ nuniq, int rows, int K,
                                            int th, int k0, int k1, int u_base, float* __restrict__ out2, size_t zstride) {
    __shared__ __align__(16) uint8_t Raw[NMAT][MB_MT * 210];   // one superblock of the block's rows, per matrix
    __shared__ __align__(16) __half As_h[NMAT][MB_MT][MB_LD2], As_l[NMAT][MB_MT][MB_LD2];
    __shared__ __align__(16) __half Xs_h[MB_NPM][MB_LD2], Xs_l[MB_NPM][MB_LD2];
    const int u = u_base + blockIdx.y;
    if (u >= *nuniq) return;
    const int e = uniq[u];
    const int ne = counts[e];
    if (ne <= th) return;
    const int off = offs[e];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, tq = lane & 3;
    const int row0 = blockIdx.x * MB_MT;
    const int p0 = list[off];
    const int nbtot = K / 256;   // superblocks per weight row
    const int kind[2] = {k0, k1};
    const uint8_t* Wm[2];
    Wm[0] = (const uint8_t*)tab[p0 * 3 + proj];
    Wm[1] = NMAT == 2 ? (const uint8_t*)tab[p0 * 3 + proj + 1] : Wm[0];
    // split-K: grid z = ks parts; part z covers K in [kbeg, kbeg + Kp) (absolute offsets into the weight rows and X)
    const int Kp = K / gridDim.z, kbeg = blockIdx.z * Kp;
    // pair tiles: the expert's pairs in tiles of MB_NPM (one pass over the weights per tile; a tile is one pass for <= 64
    // pairs, the usual case at the prefill chunk size)
    for (int pt = 0; pt < ne; pt += MB_NPM) {
    const int nt = min(MB_NPM, ne - pt);   // pairs of this tile
    float acc[NMAT][8][4], accx[NMAT][8][4];   // hi*hi; (hi*lo + lo*hi) * MB_LO_SCALE
    #pragma unroll
    for (int m = 0; m < NMAT; ++m)
        #pragma unroll
        for (int nc = 0; nc < 8; ++nc)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[m][nc][c] = accx[m][nc][c] = 0.f;
    for (int sb = kbeg / 256; sb < (kbeg + Kp) / 256; ++sb) {
        __syncthreads();  // previous superblock's readers are done
        // 1. the block's 64 rows of superblock sb, per matrix, to shared memory
        for (int m = 0; m < NMAT; ++m) {
            const int bb = mb_bb(kind[m]);
            const uint8_t* src = Wm[m] + (size_t)row0 * nbtot * bb + (size_t)sb * bb;
            if (bb % 16 == 0) {
                const int c16 = bb / 16;
                for (int i = tid; i < MB_MT * c16; i += 128) {
                    const int r = i / c16, c = i - r * c16;
                    *reinterpret_cast<uint4*>(&Raw[m][r * bb + 16 * c]) =
                        *reinterpret_cast<const uint4*>(src + (size_t)r * nbtot * bb + 16 * c);
                }
            } else {   // Q6_K superblocks (210 bytes): 2-byte units
                const int c2 = bb / 2;
                for (int i = tid; i < MB_MT * c2; i += 128) {
                    const int r = i / c2, c = i - r * c2;
                    *reinterpret_cast<uint16_t*>(&Raw[m][r * bb + 2 * c]) =
                        *reinterpret_cast<const uint16_t*>(src + (size_t)r * nbtot * bb + 2 * c);
                }
            }
        }
        __syncthreads();  // superblock staged
        for (int kk = 0; kk < 256; kk += MB_KS) {
            const int kc = sb * 256 + kk;   // absolute K of this chunk
            // 2a. pairs' inputs of the chunk -> Xs_h, Xs_l (hi/lo f16 split of the f32 values)
            for (int i = tid; i < MB_NPM * (MB_KS / 8); i += 128) {
                const int j = i / (MB_KS / 8), c8 = i - j * (MB_KS / 8);
                uint4 vh = make_uint4(0, 0, 0, 0), vl = make_uint4(0, 0, 0, 0);
                if (j < nt) {
                    const int p = list[off + pt + j];
                    const float* src = in + (size_t)(p / IN_DIV) * K + kc + c8 * 8;
                    const float4 a = *reinterpret_cast<const float4*>(src);
                    const float4 b = *reinterpret_cast<const float4*>(src + 4);
                    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                    mb_split8(v, vh, vl);
                }
                *reinterpret_cast<uint4*>(&Xs_h[j][c8 * 8]) = vh;
                *reinterpret_cast<uint4*>(&Xs_l[j][c8 * 8]) = vl;
            }
            // 2b. weight rows of the chunk: dequantised from the staged superblock, split into As_h, As_l
            for (int i = tid; i < NMAT * MB_MT * (MB_KS / 8); i += 128) {
                const int m = i / (MB_MT * (MB_KS / 8));
                const int rem = i - m * MB_MT * (MB_KS / 8);
                const int r = rem / (MB_KS / 8), it = rem - r * (MB_KS / 8);
                const uint8_t* blk = &Raw[m][r * mb_bb(kind[m])];
                float v[8];
                gg_dequant8f(kind[m], blk, kk + it * 8, v);
                uint4 vh, vl;
                mb_split8(v, vh, vl);
                *reinterpret_cast<uint4*>(&As_h[m][r][it * 8]) = vh;
                *reinterpret_cast<uint4*>(&As_l[m][r][it * 8]) = vl;
            }
            __syncthreads();  // As / Xs ready
            #pragma unroll
            for (int ks = 0; ks < MB_KS / 16; ++ks) {
                uint32_t ah[NMAT][4], al[NMAT][4];
                #pragma unroll
                for (int m = 0; m < NMAT; ++m) {
                    const int ro = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, co = ks * 16 + ((lane >> 4) & 1) * 8;
                    gg_ldsm_x4(ah[m], &As_h[m][ro][co]);
                    gg_ldsm_x4(al[m], &As_l[m][ro][co]);
                }
                #pragma unroll
                for (int nc = 0; nc < 8; ++nc) {
                    if (nc * 8 >= nt) break;   // no pairs in this 8-column tile (uniform over the block)
                    uint32_t bh[2], bl[2];
                    gg_ldsm_x2(bh, &Xs_h[nc * 8 + (lane & 7)][ks * 16 + ((lane >> 3) & 1) * 8]);
                    gg_ldsm_x2(bl, &Xs_l[nc * 8 + (lane & 7)][ks * 16 + ((lane >> 3) & 1) * 8]);
                    #pragma unroll
                    for (int m = 0; m < NMAT; ++m) {
                        gg_mma(acc[m][nc], ah[m], bh);
                        gg_mma(accx[m][nc], ah[m], bl);
                        gg_mma(accx[m][nc], al[m], bh);
                    }
                }
            }
            __syncthreads();  // mma done with As / Xs
        }
    }
    #pragma unroll
    for (int m = 0; m < NMAT; ++m)
        #pragma unroll
        for (int nc = 0; nc < 8; ++nc)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[m][nc][c] += accx[m][nc][c] * (1.0f / MB_LO_SCALE);
    // C fragment: c0, c1 = (row g, pairs 2tq, 2tq+1), c2, c3 = (row g+8, same pairs)
    #pragma unroll
    for (int nc = 0; nc < 8; ++nc) {
        #pragma unroll
        for (int cn = 0; cn < 2; ++cn) {
            const int j = nc * 8 + 2 * tq + cn;
            if (j >= nt) continue;
            const int p = list[off + pt + j];
            #pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int r = row0 + warp * 16 + g + ri * 8;
                const float v0 = acc[0][nc][ri * 2 + cn];
                const size_t po = (size_t)blockIdx.z * zstride + (size_t)p * rows + r;
                if (NMAT == 2) {
                    const float v1 = acc[1][nc][ri * 2 + cn];
                    if (gridDim.z == 1) out[po] = v0 / (1.0f + expf(-v0)) * v1;   // fused SwiGLU
                    else { out[po] = v0; out2[po] = v1; }                          // raw partials, see mb_gu_sum
                } else {
                    out[po] = v0;
                }
            }
        }
    }
    __syncthreads();   // the next tile's staging writes Raw / As / Xs
    }
}

extern "C" __global__ void mb_gu_mma(const unsigned long long* __restrict__ tab, const float* __restrict__ X,
                                     float* __restrict__ hid, const int* __restrict__ counts, const int* __restrict__ offs,
                                     const int* __restrict__ list, const int* __restrict__ uniq,
                                     const int* __restrict__ nuniq, int rows, int K, int th, int kg, int ku, int u_base,
                                     float* __restrict__ hid2, unsigned long long zstride) {
    mb_gemm_mma<8, 2>(tab, 0, X, hid, counts, offs, list, uniq, nuniq, rows, K, th, kg, ku, u_base, hid2, zstride);
}

extern "C" __global__ void mb_down_mma(const unsigned long long* __restrict__ tab, const float* __restrict__ hid,
                                       float* __restrict__ dn, const int* __restrict__ counts, const int* __restrict__ offs,
                                       const int* __restrict__ list, const int* __restrict__ uniq,
                                       const int* __restrict__ nuniq, int rows, int K, int th, int kd, int u_base,
                                       unsigned long long zstride) {
    mb_gemm_mma<1, 1>(tab, 2, hid, dn, counts, offs, list, uniq, nuniq, rows, K, th, kd, 0, u_base, dn, zstride);
}

// Split-K epilogues (grid z = ks > 1 in gate/up and down). Partials are per part z at z * zstride floats: gate in pg,
// up in pu (gate/up), down in pg (down). Sum over z in part order, then SwiGLU (gate/up) into hid. Only the pairs of
// the experts u_base .. u_base + grid.y - 1 are written, the same set the expert kernels touched.
extern "C" __global__ void __launch_bounds__(256) mb_gu_sum(const float* __restrict__ pg, const float* __restrict__ pu,
                                                           float* __restrict__ hid, const int* __restrict__ counts,
                                                           const int* __restrict__ offs, const int* __restrict__ list,
                                                           const int* __restrict__ uniq, const int* __restrict__ nuniq,
                                                           int ff, int ks, unsigned long long zstride, int u_base) {
    const int u = u_base + blockIdx.y;
    if (u >= *nuniq) return;
    const int e = uniq[u], ne = counts[e], off = offs[e];
    const int f = blockIdx.x * 256 + threadIdx.x;
    if (f >= ff) return;
    for (int j = 0; j < ne; ++j) {
        const size_t i = (size_t)list[off + j] * ff + f;
        float g = 0.f, v = 0.f;
        for (int z = 0; z < ks; ++z) {
            g += pg[(size_t)z * zstride + i];
            v += pu[(size_t)z * zstride + i];
        }
        hid[i] = g / (1.0f + expf(-g)) * v;
    }
}

extern "C" __global__ void __launch_bounds__(256) mb_dn_sum(const float* __restrict__ pd, float* __restrict__ dn,
                                                           const int* __restrict__ counts, const int* __restrict__ offs,
                                                           const int* __restrict__ list, const int* __restrict__ uniq,
                                                           const int* __restrict__ nuniq, int d, int ks,
                                                           unsigned long long zstride, int u_base) {
    const int u = u_base + blockIdx.y;
    if (u >= *nuniq) return;
    const int e = uniq[u], ne = counts[e], off = offs[e];
    const int f = blockIdx.x * 256 + threadIdx.x;
    if (f >= d) return;
    for (int j = 0; j < ne; ++j) {
        const size_t i = (size_t)list[off + j] * d + f;
        float s = 0.f;
        for (int z = 0; z < ks; ++z) s += pd[(size_t)z * zstride + i];
        dn[i] = s;
    }
}
