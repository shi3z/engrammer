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

#define MB_MAXB 64
#define MB_NP 512          // pairs per call (MB_MAXB * 8)
#define MB_NT 4            // tokens per shared-memory chunk in the f32 path
#define MB_ROWS 8          // rows per block of the f32 path and of mb_*_rows (one warp per row)
#define MB_MT 64           // rows per block of the mma path (4 warps x m16)
#define MB_KC 64           // K values per mma chunk
#define MB_NPM 64          // pairs per mma block (one pass: an expert has at most MAXB tokens)
#define MB_LD 72           // smem row stride (halves) of the mma tiles

__device__ __forceinline__ float mb_dot(int kind, const uint8_t* wr, const float* x, int nb, int lane) {
    return kind == 0 ? dot_q4k(wr, x, nb, lane) : (kind == 1 ? dot_q5k(wr, x, nb, lane) : dot_q6k(wr, x, nb, lane));
}

__device__ __forceinline__ int mb_bb(int kind) { return kind == 0 ? 144 : (kind == 1 ? 176 : 210); }

// Dense f32 rows: Y[b, r] = dot(W[r], X[b]) for r < rows, b < B. One warp per row; the row is read once and reused
// from registers/L1 for all B tokens. K multiple of 128.
extern "C" __global__ void mb_f32_rows(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
                                       int rows, int K, int B) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * MB_ROWS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const float* w = W + (size_t)r * K;
    for (int b = 0; b < B; ++b) {
        const float* x = X + (size_t)b * K;
        float acc = 0.f;
        for (int k = lane * 4; k < K; k += 128) {
            const float4 wv = *reinterpret_cast<const float4*>(w + k);
            const float4 xv = *reinterpret_cast<const float4*>(x + k);
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        acc = warp_sum(acc);
        if (lane == 0) Y[(size_t)b * rows + r] = acc;
    }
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

extern "C" __global__ void mb_q8_rows(const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
                                      int rows, int K, int B) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * MB_ROWS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int nb = K / 32;
    const uint8_t* wr = W + (size_t)r * nb * 34;
    for (int b = 0; b < B; ++b) {
        float acc = mb_dot_q8(wr, X + (size_t)b * K, nb, lane);
        acc = warp_sum(acc);
        if (lane == 0) Y[(size_t)b * rows + r] = acc;
    }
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

// f32 path. Block = (row tile of 8 rows, uniq slot). Expert e = uniq[blockIdx.y]; blocks of experts with count > th
// return. The input rows of the expert's pairs (IN_DIV: pair p reads in row p / IN_DIV) are staged MB_NT at a time in
// dynamic shared memory; each warp takes one row and dots it with each staged input. NMAT = 2: gate (proj 0, kind k0)
// and up (proj 1, kind k1) with the SwiGLU epilogue; NMAT = 1: the down projection (proj 2, kind k0), raw output.
template <int IN_DIV, int NMAT>
__device__ __forceinline__ void mb_gemv_f32(const unsigned long long* __restrict__ tab, int proj, const float* __restrict__ in,
                                            float* __restrict__ out, const int* __restrict__ counts,
                                            const int* __restrict__ offs, const int* __restrict__ list,
                                            const int* __restrict__ uniq, const int* __restrict__ nuniq, int rows, int K,
                                            int th, int k0, int k1, int u_base) {
    extern __shared__ float mxs[];
    const int u = u_base + blockIdx.y;
    if (u >= *nuniq) return;
    const int e = uniq[u];
    const int ne = counts[e];
    if (ne > th) return;
    const int off = offs[e];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row = blockIdx.x * MB_ROWS + warp;
    const int p0 = list[off];
    const uint8_t* W0 = (const uint8_t*)tab[p0 * 3 + proj];
    const uint8_t* W1 = NMAT == 2 ? (const uint8_t*)tab[p0 * 3 + proj + 1] : W0;
    const int nb = K / 256;
    const uint8_t* wr0 = W0 + (size_t)row * nb * mb_bb(k0);
    const uint8_t* wr1 = W1 + (size_t)row * nb * mb_bb(k1);
    for (int c0 = 0; c0 < ne; c0 += MB_NT) {
        const int nt = min(MB_NT, ne - c0);
        __syncthreads();
        for (int i = tid; i < nt * K; i += 256) {
            const int j = i / K, k = i - j * K;
            const int p = list[off + c0 + j];
            mxs[i] = in[(size_t)(p / IN_DIV) * K + k];
        }
        __syncthreads();
        for (int j = 0; j < nt; ++j) {
            const float* x = mxs + j * K;
            float a0 = warp_sum(mb_dot(k0, wr0, x, nb, lane));
            if (NMAT == 2) {
                const float a1 = warp_sum(mb_dot(k1, wr1, x, nb, lane));
                if (lane == 0) {
                    const int p = list[off + c0 + j];
                    out[(size_t)p * rows + row] = a0 / (1.0f + expf(-a0)) * a1;
                }
            } else {
                if (lane == 0) {
                    const int p = list[off + c0 + j];
                    out[(size_t)p * rows + row] = a0;
                }
            }
        }
    }
}

extern "C" __global__ void mb_gu_f32(const unsigned long long* __restrict__ tab, const float* __restrict__ X,
                                     float* __restrict__ hid, const int* __restrict__ counts, const int* __restrict__ offs,
                                     const int* __restrict__ list, const int* __restrict__ uniq,
                                     const int* __restrict__ nuniq, int rows, int K, int th, int kg, int ku, int u_base) {
    mb_gemv_f32<8, 2>(tab, 0, X, hid, counts, offs, list, uniq, nuniq, rows, K, th, kg, ku, u_base);
}

extern "C" __global__ void mb_down_f32(const unsigned long long* __restrict__ tab, const float* __restrict__ hid,
                                       float* __restrict__ dn, const int* __restrict__ counts, const int* __restrict__ offs,
                                       const int* __restrict__ list, const int* __restrict__ uniq,
                                       const int* __restrict__ nuniq, int rows, int K, int th, int kd, int u_base) {
    mb_gemv_f32<1, 1>(tab, 2, hid, dn, counts, offs, list, uniq, nuniq, rows, K, th, kd, 0, u_base);
}

// f16 tensor-core path for experts with count > th. Block = 128 threads (4 warps x 16 rows), 64 rows of one expert.
// Per K chunk of 64: the pairs' inputs are converted to f16 into Xs[pair][k]; the weight rows are dequantised once
// into As[row][k] (f16, GGUF values d*sc*q - dmin*m rounded to f16); mma.sync m16n8k16 accumulates in f32 registers
// (one accumulator per pair tile of 8 and row tile of 16). NMAT = 2 fuses gate and up with the SwiGLU epilogue.
template <int IN_DIV, int NMAT>
__device__ __forceinline__ void mb_gemm_mma(const unsigned long long* __restrict__ tab, int proj, const float* __restrict__ in,
                                            float* __restrict__ out, const int* __restrict__ counts,
                                            const int* __restrict__ offs, const int* __restrict__ list,
                                            const int* __restrict__ uniq, const int* __restrict__ nuniq, int rows, int K,
                                            int th, int k0, int k1, int u_base) {
    __shared__ __align__(16) __half As[NMAT][MB_MT][MB_LD];
    __shared__ __align__(16) __half Xs[MB_NPM][MB_LD];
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
    const int nb = K / 256;
    const int kind[2] = {k0, k1};
    const uint8_t* Wm[2];
    Wm[0] = (const uint8_t*)tab[p0 * 3 + proj];
    Wm[1] = NMAT == 2 ? (const uint8_t*)tab[p0 * 3 + proj + 1] : Wm[0];
    float acc[NMAT][8][4];
    #pragma unroll
    for (int m = 0; m < NMAT; ++m)
        #pragma unroll
        for (int nc = 0; nc < 8; ++nc)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[m][nc][c] = 0.f;

    for (int kc = 0; kc < K; kc += MB_KC) {
        __syncthreads();  // previous chunk's mma done with As / Xs
        for (int i = tid; i < MB_NPM * 8; i += 128) {
            const int j = i >> 3, c8 = i & 7;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (j < ne) {
                const int p = list[off + j];
                const float* src = in + (size_t)(p / IN_DIV) * K + kc + c8 * 8;
                const float4 a = *reinterpret_cast<const float4*>(src);
                const float4 b = *reinterpret_cast<const float4*>(src + 4);
                __half2 h[4] = {__floats2half2_rn(a.x, a.y), __floats2half2_rn(a.z, a.w),
                                __floats2half2_rn(b.x, b.y), __floats2half2_rn(b.z, b.w)};
                val = *reinterpret_cast<uint4*>(h);
            }
            *reinterpret_cast<uint4*>(&Xs[j][c8 * 8]) = val;
        }
        for (int i = tid; i < NMAT * MB_MT * 8; i += 128) {
            const int m = i / (MB_MT * 8);
            const int rem = i - m * MB_MT * 8;
            const int r = rem >> 3, it = rem & 7;
            const int bb = mb_bb(kind[m]);
            const uint8_t* blk = Wm[m] + (size_t)(row0 + r) * nb * bb + (size_t)(kc >> 8) * bb;
            gg_dequant8(kind[m], blk, (kc & 255) + it * 8, reinterpret_cast<__half2*>(&As[m][r][it * 8]));
        }
        __syncthreads();  // As / Xs ready
        #pragma unroll
        for (int ks = 0; ks < MB_KC / 16; ++ks) {
            uint32_t a[NMAT][4];
            #pragma unroll
            for (int m = 0; m < NMAT; ++m)
                gg_ldsm_x4(a[m], &As[m][warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][ks * 16 + ((lane >> 4) & 1) * 8]);
            #pragma unroll
            for (int nc = 0; nc < 8; ++nc) {
                uint32_t b[2];
                gg_ldsm_x2(b, &Xs[nc * 8 + (lane & 7)][ks * 16 + ((lane >> 3) & 1) * 8]);
                #pragma unroll
                for (int m = 0; m < NMAT; ++m) gg_mma(acc[m][nc], a[m], b);
            }
        }
    }
    // C fragment: c0, c1 = (row g, pairs 2tq, 2tq+1), c2, c3 = (row g+8, same pairs)
    #pragma unroll
    for (int nc = 0; nc < 8; ++nc) {
        #pragma unroll
        for (int cn = 0; cn < 2; ++cn) {
            const int j = nc * 8 + 2 * tq + cn;
            if (j >= ne) continue;
            const int p = list[off + j];
            #pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int r = row0 + warp * 16 + g + ri * 8;
                const float v0 = acc[0][nc][ri * 2 + cn];
                out[(size_t)p * rows + r] = NMAT == 2 ? v0 / (1.0f + expf(-v0)) * acc[1][nc][ri * 2 + cn] : v0;
            }
        }
    }
}

extern "C" __global__ void mb_gu_mma(const unsigned long long* __restrict__ tab, const float* __restrict__ X,
                                     float* __restrict__ hid, const int* __restrict__ counts, const int* __restrict__ offs,
                                     const int* __restrict__ list, const int* __restrict__ uniq,
                                     const int* __restrict__ nuniq, int rows, int K, int th, int kg, int ku, int u_base) {
    mb_gemm_mma<8, 2>(tab, 0, X, hid, counts, offs, list, uniq, nuniq, rows, K, th, kg, ku, u_base);
}

extern "C" __global__ void mb_down_mma(const unsigned long long* __restrict__ tab, const float* __restrict__ hid,
                                       float* __restrict__ dn, const int* __restrict__ counts, const int* __restrict__ offs,
                                       const int* __restrict__ list, const int* __restrict__ uniq,
                                       const int* __restrict__ nuniq, int rows, int K, int th, int kd, int u_base) {
    mb_gemm_mma<1, 1>(tab, 2, hid, dn, counts, offs, list, uniq, nuniq, rows, K, th, kd, 0, u_base);
}
