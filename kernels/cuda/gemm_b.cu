// Kernel family: gemm_b. Batched decode GEMM: Y[B][rows] = X[B][K] * W^T, W in GGUF block format (Q8_0, Q4_K, Q5_K,
// Q6_K) or F32 / BF16. Every weight row is read from VRAM once per call, for the whole batch.
//
// Entry points (extern "C"):
//   gemm_b_small_<kind>          B <= 8. One warp per row; the row bytes are decoded once and all B dot products are
//                                accumulated in registers (lane mapping of gemv_quant.cu). Block 256 = 8 rows.
//   gemm_b_tile<BT>_<kind>       BT in {16, 32, 64} tokens per block (BT >= B). Block owns 64 weight rows. The
//                                weights of a 64-value K chunk are dequantised once into smem (Ws[k][row]) and the
//                                token dimension is a register tile (4 rows x BT/16 tokens per thread). f32 FMA.
//   gemm_b_argmax<BT>_<kind>     Same tile; instead of Y it writes, per (token, block), the max logit and its row
//                                index: pval[t * nblk + blk], pidx[t * nblk + blk]. Logits are never stored.
//   gemm_b_argmax_final          One block per token: reduces the nblk partials to ids[t] (lowest index on ties).
// Activations X are f32 and read as f32; accumulation is f32 (no f16 rounding on any path).
// gemm_b_mma<BT>_<kind> / gemm_b_mmaf / gemm_b_mmaargmax: mma v2 for Q8_0 / Q4_K / Q5_K / Q6_K (gb_mma2): exact
// integer weights, f16 hi/lo X, scales applied per k16 step; F32 / BF16 use the v1 split-both-operands kernel.
// Requirements (checked by the Rust wrapper): K % 256 == 0 for the K-quants and for the Q8_0 mma path, K % 64 otherwise.
#include <stdint.h>
#include <cuda_fp16.h>

#define GB_BR 64
#define GB_KC 64

enum { GB_Q8 = 0, GB_Q4 = 1, GB_Q5 = 2, GB_Q6 = 3, GB_F32 = 4, GB_BF16 = 5 };

__device__ __forceinline__ float gb_f16(const uint8_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

__device__ __forceinline__ uint32_t gb_ld32(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint32_t gb_ld16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ void gb_scale_min_k4(int j, const uint8_t* q, uint8_t* sc, uint8_t* m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ float gb_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// Bytes of one weight row of K values.
template <int KIND>
__device__ __forceinline__ size_t gb_row_bytes(int K) {
    if constexpr (KIND == GB_Q8) return (size_t)(K / 32) * 34;
    else if constexpr (KIND == GB_Q4) return (size_t)(K / 256) * 144;
    else if constexpr (KIND == GB_Q5) return (size_t)(K / 256) * 176;
    else if constexpr (KIND == GB_Q6) return (size_t)(K / 256) * 210;
    else if constexpr (KIND == GB_F32) return (size_t)K * 4;
    else return (size_t)K * 2;
}

// Dequantise the 16 values k0..k0+15 (k0 % 16 == 0) of one weight row into out[0..15].
template <int KIND>
__device__ __forceinline__ void gb_seg16(const uint8_t* __restrict__ row, int k0, float* out) {
    if constexpr (KIND == GB_Q8) {
        // 34-byte blocks keep every quant pair 2-byte aligned: read 8 x 16 bits instead of 16 bytes.
        const uint8_t* blk = row + (size_t)(k0 >> 5) * 34;
        const float d = gb_f16(blk);
        const uint16_t* p = reinterpret_cast<const uint16_t*>(blk + 2 + (k0 & 31));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = p[i];
            out[2 * i] = d * (float)(int8_t)(v & 0xff);
            out[2 * i + 1] = d * (float)(int8_t)(v >> 8);
        }
    } else if constexpr (KIND == GB_Q4 || KIND == GB_Q5) {
        // Q4_K: 144-byte super-block (f16 d, f16 dmin, 12 scale bytes, 128 nibble bytes at 16).
        // Q5_K: 176-byte super-block (f16 d, f16 dmin, 12 scale bytes, 32 high-bit bytes at 16, nibbles at 48).
        const int BLK = KIND == GB_Q4 ? 144 : 176;
        const int QS = KIND == GB_Q4 ? 16 : 48;
        const uint8_t* blk = row + (size_t)(k0 >> 8) * BLK;
        const int e0 = k0 & 255, s = e0 >> 5, c = s >> 1, hi = s & 1, lo = e0 & 31;
        const float d = gb_f16(blk), dmin = gb_f16(blk + 2);
        uint8_t sc, m;
        gb_scale_min_k4(s, blk + 4, &sc, &m);
        const float ds = d * sc, mn = dmin * m;
        const uint8_t* qs = blk + QS + c * 32;
        const uint8_t* qh = blk + 16;
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            const int idx = lo + l;
            const uint8_t byte = qs[idx];
            int nib = hi ? (byte >> 4) : (byte & 0xf);
            if constexpr (KIND == GB_Q5) nib += ((qh[idx] >> s) & 1) ? 16 : 0;
            out[l] = ds * nib - mn;
        }
    } else if constexpr (KIND == GB_Q6) {
        // Q6_K: 210-byte super-block (128 low bytes, 64 high bytes, 16 int8 scales, f16 d).
        const uint8_t* blk = row + (size_t)(k0 >> 8) * 210;
        const int e0 = k0 & 255, h = e0 >> 7, qq = (e0 >> 5) & 3, lo = e0 & 31;
        const float d = gb_f16(blk + 208);
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const uint8_t* ql = blk + h * 64 + (qq & 1) * 32;
        const uint8_t* qh = blk + 128 + h * 32;
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            const int ll = lo + l;
            const uint8_t src = ql[ll];
            const int nib = (qq >> 1) ? (src >> 4) : (src & 0xf);
            const int q = (nib | (((qh[ll] >> (2 * qq)) & 3) << 4)) - 32;
            out[l] = d * sc[h * 8 + 2 * qq + (ll >> 4)] * q;
        }
    } else if constexpr (KIND == GB_F32) {
        const float* f = reinterpret_cast<const float*>(row);
        #pragma unroll
        for (int l = 0; l < 16; ++l) out[l] = f[k0 + l];
    } else {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(row);
        #pragma unroll
        for (int l = 0; l < 16; ++l) out[l] = __uint_as_float(((uint32_t)h[k0 + l]) << 16);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Small path: one warp per row, B <= 8 dot products per row, row bytes read once.

// Accumulates acc[b] += dot(row, X[b]) over this lane's share of the row. X is [B][K] f32.
template <int KIND, int BM>
__device__ __forceinline__ void gb_small_row(const uint8_t* __restrict__ wr, const float* __restrict__ X, int K, int ldx, int B,
                                             int lane, float* acc) {
    if constexpr (KIND == GB_Q8) {
        const int nb = K / 32;
        const int g = lane >> 3, j = lane & 7;
        for (int b0 = 0; b0 < nb; b0 += 4) {
            const int b = b0 + g;
            if (b < nb) {
                const uint8_t* blk = wr + b * 34;
                const float d = gb_f16(blk);
                const uint32_t h0 = gb_ld16(blk + 2 + 4 * j), h1 = gb_ld16(blk + 4 + 4 * j);
                const float w0 = (float)(int8_t)(h0 & 0xff), w1 = (float)(int8_t)(h0 >> 8);
                const float w2 = (float)(int8_t)(h1 & 0xff), w3 = (float)(int8_t)(h1 >> 8);
                #pragma unroll
                for (int bb = 0; bb < BM; ++bb) {
                    if (bb < B) {
                        const float4 xv = *reinterpret_cast<const float4*>(X + (size_t)bb * ldx + b * 32 + 4 * j);
                        acc[bb] += d * (w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w);
                    }
                }
            }
        }
    } else if constexpr (KIND == GB_Q4 || KIND == GB_Q5) {
        const int nb = K / 256;
        const int c = lane >> 3, l0 = 4 * (lane & 7);
        const int BLK = KIND == GB_Q4 ? 144 : 176;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wr + b * BLK;
            const float d = gb_f16(blk), dmin = gb_f16(blk + 2);
            uint8_t sc0, m0, sc1, m1;
            gb_scale_min_k4(2 * c, blk + 4, &sc0, &m0);
            gb_scale_min_k4(2 * c + 1, blk + 4, &sc1, &m1);
            const float d0 = d * sc0, mn0 = dmin * m0, d1 = d * sc1, mn1 = dmin * m1;
            uint32_t w, hw = 0;
            if constexpr (KIND == GB_Q4) {
                w = gb_ld32(blk + 16 + 4 * lane);
            } else {
                w = gb_ld32(blk + 48 + 4 * lane);
                hw = gb_ld32(blk + 16 + 4 * (lane & 7));
            }
            #pragma unroll
            for (int bb = 0; bb < BM; ++bb) {
                if (bb < B) {
                    const float* xb = X + (size_t)bb * ldx + b * 256 + 64 * c + l0;
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int byte = (w >> (8 * t)) & 0xff;
                        if constexpr (KIND == GB_Q4) {
                            acc[bb] += (d0 * (byte & 0xf) - mn0) * xb[t];
                            acc[bb] += (d1 * (byte >> 4) - mn1) * xb[32 + t];
                        } else {
                            const int hb = (hw >> (8 * t)) & 0xff;
                            const int lo = (byte & 0xf) + (((hb >> (2 * c)) & 1) ? 16 : 0);
                            const int hi = (byte >> 4) + (((hb >> (2 * c + 1)) & 1) ? 16 : 0);
                            acc[bb] += (d0 * lo - mn0) * xb[t];
                            acc[bb] += (d1 * hi - mn1) * xb[32 + t];
                        }
                    }
                }
            }
        }
    } else if constexpr (KIND == GB_Q6) {
        const int nb = K / 256;
        const int hsc = lane >> 4;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wr + b * 210;
            const float d = gb_f16(blk + 208);
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t P = blk[h * 64 + lane], Q = blk[h * 64 + 32 + lane], H = blk[128 + h * 32 + lane];
                #pragma unroll
                for (int qq = 0; qq < 4; ++qq) {
                    const uint8_t src = (qq & 1) ? Q : P;
                    const int nib = (qq >> 1) ? (src >> 4) : (src & 0xf);
                    const int q = (nib | (((H >> (2 * qq)) & 3) << 4)) - 32;
                    const float dsc = d * sc[h * 8 + 2 * qq + hsc] * q;
                    #pragma unroll
                    for (int bb = 0; bb < BM; ++bb) {
                        if (bb < B) acc[bb] += dsc * X[(size_t)bb * ldx + b * 256 + h * 128 + qq * 32 + lane];
                    }
                }
            }
        }
    } else {
        // F32 and BF16: lanes stride over K (coalesced row reads).
        for (int k = lane; k < K; k += 32) {
            float w;
            if constexpr (KIND == GB_F32) w = reinterpret_cast<const float*>(wr)[k];
            else w = __uint_as_float(((uint32_t)reinterpret_cast<const uint16_t*>(wr)[k]) << 16);
            #pragma unroll
            for (int bb = 0; bb < BM; ++bb) {
                if (bb < B) acc[bb] += w * X[(size_t)bb * ldx + k];
            }
        }
    }
}

template <int KIND, int BM>
__device__ __forceinline__ void gb_small(const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
                                         int rows, int K, int B) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    float acc[BM];
    #pragma unroll
    for (int bb = 0; bb < BM; ++bb) acc[bb] = 0.f;
    gb_small_row<KIND, BM>(W + (size_t)row * gb_row_bytes<KIND>(K), X, K, K, B, lane, acc);
    #pragma unroll
    for (int bb = 0; bb < BM; ++bb) {
        const float v = gb_warp_sum(acc[bb]);
        if (lane == 0 && bb < B) Y[(size_t)bb * rows + row] = v;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Tile path: block = 256 threads, 64 weight rows, BT tokens. Thread (tx = tid & 15, ty = tid >> 4) owns rows
// tx + 16 i (i < 4) and tokens ty + 16 j (j < BT / 16).

template <int KIND, int BT, bool ARG>
__device__ __forceinline__ void gb_tile(const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
                                        float* __restrict__ pval, int* __restrict__ pidx, int rows, int K, int B) {
    constexpr int TT = BT / 16;
    __shared__ __align__(16) float Ws[GB_KC * GB_BR];  // [k][row], dequantised weights of the chunk
    __shared__ __align__(16) float Xs[BT * GB_KC];     // [t][k], activations of the chunk
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r0 = blockIdx.x * GB_BR;
    float acc[4][TT];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < TT; ++j) acc[i][j] = 0.f;

    // dequant task: row (tid & 63), 16-value segment (tid >> 6) of the 64-value chunk
    const int drow = tid >> 2, dseg = tid & 3;  // a warp reads 8 rows x 4 segments: fewer sectors per load
    const bool drow_ok = r0 + drow < rows;
    const uint8_t* wrow = W + (size_t)(drow_ok ? r0 + drow : 0) * gb_row_bytes<KIND>(K);

    constexpr int NX = BT / 16;  // float4 activation slots per thread per chunk
    float4 xr[NX];
    float tmp[16];
    // Global loads of chunk kc into registers (activations: BT tokens x 64 values, zero beyond B; weights: 16 values).
    auto load_chunk = [&](int kc) {
        #pragma unroll
        for (int i = 0; i < NX; ++i) {
            const int idx = tid + 256 * i;
            const int t = idx >> 4, q4 = idx & 15;
            xr[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < B) xr[i] = *reinterpret_cast<const float4*>(X + (size_t)t * K + kc + q4 * 4);
        }
        if (drow_ok) {
            gb_seg16<KIND>(wrow, kc + 16 * dseg, tmp);
        } else {
            #pragma unroll
            for (int l = 0; l < 16; ++l) tmp[l] = 0.f;
        }
    };
    load_chunk(0);
    for (int kc = 0; kc < K; kc += GB_KC) {
        #pragma unroll
        for (int i = 0; i < NX; ++i) {
            const int idx = tid + 256 * i;
            *reinterpret_cast<float4*>(&Xs[(idx >> 4) * GB_KC + (idx & 15) * 4]) = xr[i];
        }
        #pragma unroll
        for (int l = 0; l < 16; ++l) Ws[(16 * dseg + l) * GB_BR + drow] = tmp[l];
        __syncthreads();
        if (kc + GB_KC < K) load_chunk(kc + GB_KC);  // in flight while the chunk below is multiplied

        #pragma unroll 4
        for (int kk = 0; kk < GB_KC; ++kk) {
            float w[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) w[i] = Ws[kk * GB_BR + tx + 16 * i];
            #pragma unroll
            for (int j = 0; j < TT; ++j) {
                const float x = Xs[(ty + 16 * j) * GB_KC + kk];
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[i][j] += x * w[i];
            }
        }
        __syncthreads();
    }

    if constexpr (!ARG) {
        #pragma unroll
        for (int j = 0; j < TT; ++j) {
            const int t = ty + 16 * j;
            if (t >= B) continue;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = r0 + tx + 16 * i;
                if (r < rows) Y[(size_t)t * rows + r] = acc[i][j];
            }
        }
    } else {
        // per-token row maxima of this block: stage in Ws (free now), then one thread per token scans 64 rows
        #pragma unroll
        for (int j = 0; j < TT; ++j)
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = r0 + tx + 16 * i;
                Ws[(ty + 16 * j) * GB_BR + tx + 16 * i] = (r < rows) ? acc[i][j] : -INFINITY;
            }
        __syncthreads();
        if (tid < B) {
            float best = -INFINITY;
            int bi = -1;
            for (int r = 0; r < GB_BR; ++r) {
                const float v = Ws[tid * GB_BR + r];
                if (v > best) { best = v; bi = r; }
            }
            const int nblk = gridDim.x;
            pval[tid * nblk + blockIdx.x] = best;
            pidx[tid * nblk + blockIdx.x] = bi < 0 ? -1 : r0 + bi;
        }
    }
}

// Final argmax over the per-block partials of one token (block = token). Lowest row index wins ties.
extern "C" __global__ void __launch_bounds__(256) gemm_b_argmax_final(const float* __restrict__ pval,
                                                                      const int* __restrict__ pidx, int nblk,
                                                                      int* __restrict__ ids) {
    const int t = blockIdx.x, tid = threadIdx.x;
    float best = -INFINITY;
    int bi = -1;
    for (int i = tid; i < nblk; i += 256) {
        const float v = pval[t * nblk + i];
        const int id = pidx[t * nblk + i];
        if (v > best || (v == best && id >= 0 && id < bi)) { best = v; bi = id; }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[tid] = best;
    si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float v2 = sv[tid + s];
            const int i2 = si[tid + s];
            if (v2 > sv[tid] || (v2 == sv[tid] && i2 >= 0 && i2 < si[tid])) {
                sv[tid] = v2;
                si[tid] = i2;
            }
        }
        __syncthreads();
    }
    if (tid == 0) ids[t] = si[0];
}

// ---- entry points -----------------------------------------------------------------------------------------------
#define GB_SMALL_ENTRY(NAME, KIND, BM) \
extern "C" __global__ void __launch_bounds__(256) gemm_b_small##BM##_##NAME(const uint8_t* __restrict__ W, \
        const float* __restrict__ X, float* __restrict__ Y, int rows, int K, int B) { \
    gb_small<KIND, BM>(W, X, Y, rows, K, B); \
}

#define GB_TILE_ENTRY(NAME, KIND, BT) \
extern "C" __global__ void __launch_bounds__(256) gemm_b_tile##BT##_##NAME(const uint8_t* __restrict__ W, \
        const float* __restrict__ X, float* __restrict__ Y, int rows, int K, int B) { \
    gb_tile<KIND, BT, false>(W, X, Y, nullptr, nullptr, rows, K, B); \
}

#define GB_ARGMAX_ENTRY(NAME, KIND, BT) \
extern "C" __global__ void __launch_bounds__(256) gemm_b_argmax##BT##_##NAME(const uint8_t* __restrict__ W, \
        const float* __restrict__ X, float* __restrict__ pval, int* __restrict__ pidx, int rows, int K, int B) { \
    gb_tile<KIND, BT, true>(W, X, nullptr, pval, pidx, rows, K, B); \
}

#define GB_ALL_ENTRIES(NAME, KIND) \
    GB_SMALL_ENTRY(NAME, KIND, 1) \
    GB_SMALL_ENTRY(NAME, KIND, 2) \
    GB_SMALL_ENTRY(NAME, KIND, 4) \
    GB_SMALL_ENTRY(NAME, KIND, 8) \
    GB_TILE_ENTRY(NAME, KIND, 16) \
    GB_TILE_ENTRY(NAME, KIND, 32) \
    GB_TILE_ENTRY(NAME, KIND, 64) \
    GB_ARGMAX_ENTRY(NAME, KIND, 16) \
    GB_ARGMAX_ENTRY(NAME, KIND, 32) \
    GB_ARGMAX_ENTRY(NAME, KIND, 64)

GB_ALL_ENTRIES(q8_0, GB_Q8)
GB_ALL_ENTRIES(q4_k, GB_Q4)
GB_ALL_ENTRIES(q5_k, GB_Q5)
GB_ALL_ENTRIES(q6_k, GB_Q6)
GB_ALL_ENTRIES(f32, GB_F32)
GB_ALL_ENTRIES(bf16, GB_BF16)

// ---------------------------------------------------------------------------------------------------------------------
// Split-K small path (Q8_0, Q4_K, Q5_K, Q6_K). Part z of ks covers K in [z * K / ks, (z + 1) * K / ks), so each part is
// a whole number of blocks (32 for Q8_0, 256 for the K-quants; checked by the host). Partial outputs go to
// Yp + z * B * rows (f32). Three ways to sum them, all with the same partials:
//   two-stage:   gemm_b_sksmall (grid = (rows / 8, ks)) then gemm_b_splitk_reduce.
//   persistent:  gemm_b_sksmall with grid < items; block b loops over items b, b + grid, ... (item = part * groups + group).
//   last-block:  gemm_b_skdone (grid = (rows / 8, ks)). Each warp writes its partial, then one fence and an atomic counter
//                per row; the warp that brings the counter to ks - 1 sums the ks partials in part order and writes Y, and
//                sets the counter back to 0. The counters are zero when the module loads and each row's counter is reset
//                by its last warp, so no per-launch memset is needed.
// The partial of a row is the same sum as the ks = 1 path over its K range, in the warp-shuffle order of gb_small_row.
template <int KIND, int BM>
__device__ __forceinline__ void gb_sk_part(const uint8_t* __restrict__ W, const float* __restrict__ X, int rows, int K,
                                           int ks, int B, int row, int z, float* acc) {
    const int kper = K / ks;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int bb = 0; bb < BM; ++bb) acc[bb] = 0.f;
    gb_small_row<KIND, BM>(W + (size_t)row * gb_row_bytes<KIND>(K) + gb_row_bytes<KIND>(z * kper), X + (size_t)z * kper,
                           kper, K, B, lane, acc);
    #pragma unroll
    for (int bb = 0; bb < BM; ++bb) acc[bb] = gb_warp_sum(acc[bb]);
}

template <int KIND, int BM>
__device__ __forceinline__ void gb_sksmall(const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Yp,
                                           int rows, int K, int B, int ks, int ngrp, int nitems) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int item = blockIdx.x; item < nitems; item += gridDim.x) {
        const int grp = item % ngrp, z = item / ngrp;
        const int row = grp * 8 + warp;
        if (row >= rows) continue;
        float acc[BM];
        gb_sk_part<KIND, BM>(W, X, rows, K, ks, B, row, z, acc);
        float* Yo = Yp + (size_t)z * B * rows;
        #pragma unroll
        for (int bb = 0; bb < BM; ++bb)
            if (lane == 0 && bb < B) Yo[(size_t)bb * rows + row] = acc[bb];
    }
}

template <int KIND, int BM>
__device__ __forceinline__ void gb_skdone(const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Yp,
                                          float* __restrict__ Y, unsigned* __restrict__ cnt, int rows, int K, int B, int ks) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp, z = blockIdx.y;
    if (row >= rows) return;
    float acc[BM];
    gb_sk_part<KIND, BM>(W, X, rows, K, ks, B, row, z, acc);
    float* Yo = Yp + (size_t)z * B * rows;
    #pragma unroll
    for (int bb = 0; bb < BM; ++bb)
        if (lane == 0 && bb < B) Yo[(size_t)bb * rows + row] = acc[bb];
    __threadfence();
    unsigned prev = 0;
    if (lane == 0) prev = atomicAdd(&cnt[row], 1u);
    prev = __shfl_sync(0xffffffffu, prev, 0);
    if (prev != (unsigned)(ks - 1)) return;
    __threadfence();
    for (int bb = lane; bb < B; bb += 32) {
        float s = 0.f;
        for (int zz = 0; zz < ks; ++zz) s += __ldcg(Yp + (size_t)zz * B * rows + (size_t)bb * rows + row);
        Y[(size_t)bb * rows + row] = s;
    }
    if (lane == 0) cnt[row] = 0u;
}

#define GB_SK_ENTRIES(NAME, KIND, BM) \
extern "C" __global__ void __launch_bounds__(256) gemm_b_sksmall##BM##_##NAME(const uint8_t* __restrict__ W, \
        const float* __restrict__ X, float* __restrict__ Yp, int rows, int K, int B, int ks, int ngrp, int nitems) { \
    gb_sksmall<KIND, BM>(W, X, Yp, rows, K, B, ks, ngrp, nitems); \
} \
extern "C" __global__ void __launch_bounds__(256) gemm_b_skdone##BM##_##NAME(const uint8_t* __restrict__ W, \
        const float* __restrict__ X, float* __restrict__ Yp, float* __restrict__ Y, unsigned* __restrict__ cnt, \
        int rows, int K, int B, int ks) { \
    gb_skdone<KIND, BM>(W, X, Yp, Y, cnt, rows, K, B, ks); \
}

#define GB_SK_ALL(NAME, KIND) \
    GB_SK_ENTRIES(NAME, KIND, 1) \
    GB_SK_ENTRIES(NAME, KIND, 2) \
    GB_SK_ENTRIES(NAME, KIND, 4) \
    GB_SK_ENTRIES(NAME, KIND, 8)

GB_SK_ALL(q8_0, GB_Q8)
GB_SK_ALL(q4_k, GB_Q4)
GB_SK_ALL(q5_k, GB_Q5)
GB_SK_ALL(q6_k, GB_Q6)

// =====================================================================================================================
// mma path: block = 4 warps (128 threads) owns 64 weight rows; warp w owns rows 16w..16w+15 and all BT tokens.
// mma.sync.m16n8k16 (row.col, f16 inputs, f32 accumulators): M = weight rows, N = tokens, K = 16 values of the chunk.
// Used by F32 / BF16 only; Q8_0 / Q4_K / Q5_K / Q6_K use gb_mma2 (below), which needs one split operand.
// Operands are f16 hi/lo pairs: W = Wh + Wl and X = Xh + Xl, so that the product of the two hi/lo expansions is
// accurate to about 2^-22 relative per term. WS / XS select whether the lo parts are used (WS = XS = false is a
// single f16 rounding of both operands). The k chunk is 32 values (two k16 steps), staged in smem with padding.
// Split-K: grid.z = ksplit; block z reduces k in [z * K / ksplit, (z+1) * K / ksplit). Partials go to Y + z * B * rows
// and gemm_b_splitk_reduce sums them.
#define GB_PAD 40

__device__ __forceinline__ void gb_split2(float a, float b, __half2* hi, __half2* lo) {
    *hi = __floats2half2_rn(a, b);
    *lo = __floats2half2_rn(a - __low2float(*hi), b - __high2float(*hi));
}

__device__ __forceinline__ void gb_mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int KIND, int BT, bool WS, bool XS, bool ARG>
__device__ __forceinline__ void gb_mma(const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
                                       float* __restrict__ pval, int* __restrict__ pidx, int rows, int K, int B) {
    // Stage = 64 k values (4 k16 steps). Shared layout: Wh[64][PK], Wl[64][PK], Xh[BT][PK], Xl[BT][PK] (f16, PK = 72).
    // The ARG epilogue reuses the start of the buffer for its f32 [BT][64] tile after the last stage.
    constexpr int NT = BT / 8;
    constexpr int PK = 72;
    constexpr int NX = BT / 8;  // float4 activation slots per thread (BT * 16 float4 per stage over 128 threads)
    __shared__ __align__(16) __half sh[(128 + 2 * BT) * PK];
    __half* Wh = sh;
    __half* Wl = sh + 64 * PK;
    __half* Xh = sh + 128 * PK;
    __half* Xl = Xh + BT * PK;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    const int r0 = blockIdx.x * 64;
    const int kper = K / gridDim.z;
    const int kbeg = blockIdx.z * kper, kend = kbeg + kper;
    float* Yo = Y + (size_t)blockIdx.z * B * rows;

    // weight task: row tid >> 1, segments 2 * (tid & 1) and 2 * (tid & 1) + 1 of the 64-value stage
    const int wrow = tid >> 1, wseg0 = 2 * (tid & 1);
    const bool wok = r0 + wrow < rows;
    const uint8_t* wr = W + (size_t)(wok ? r0 + wrow : 0) * gb_row_bytes<KIND>(K);
    float4 xr[NX];
    float tmp[32];
    auto load = [&](int kc) {
        #pragma unroll
        for (int i = 0; i < NX; ++i) {
            const int idx = tid + 128 * i;
            xr[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            const int t = idx >> 4, q4 = idx & 15;
            if (t < B) xr[i] = *reinterpret_cast<const float4*>(X + (size_t)t * K + kc + q4 * 4);
        }
        if (wok) {
            gb_seg16<KIND>(wr, kc + 16 * wseg0, tmp);
            gb_seg16<KIND>(wr, kc + 16 * wseg0 + 16, tmp + 16);
        } else {
            #pragma unroll
            for (int l = 0; l < 32; ++l) tmp[l] = 0.f;
        }
    };
    auto store = [&]() {
        #pragma unroll
        for (int i = 0; i < NX; ++i) {
            const int idx = tid + 128 * i;
            const int t = idx >> 4, q4 = idx & 15;
            __half2 h0, h1, l0, l1;
            gb_split2(xr[i].x, xr[i].y, &h0, &l0);
            gb_split2(xr[i].z, xr[i].w, &h1, &l1);
            *reinterpret_cast<__half2*>(&Xh[t * PK + q4 * 4]) = h0;
            *reinterpret_cast<__half2*>(&Xh[t * PK + q4 * 4 + 2]) = h1;
            if (XS) {
                *reinterpret_cast<__half2*>(&Xl[t * PK + q4 * 4]) = l0;
                *reinterpret_cast<__half2*>(&Xl[t * PK + q4 * 4 + 2]) = l1;
            }
        }
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            __half2 h, l;
            gb_split2(tmp[2 * p], tmp[2 * p + 1], &h, &l);
            *reinterpret_cast<__half2*>(&Wh[wrow * PK + wseg0 * 16 + 2 * p]) = h;
            if (WS) *reinterpret_cast<__half2*>(&Wl[wrow * PK + wseg0 * 16 + 2 * p]) = l;
        }
    };

    float acc[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[nt][j] = 0.f;

    load(kbeg);
    for (int kc = kbeg; kc < kend; kc += 64) {
        store();
        __syncthreads();
        if (kc + 64 < kend) load(kc + 64);  // global loads in flight during the mma loop
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ro = warp * 16 + g, ko = ks * 16 + 2 * q;
            uint32_t a[2][4], b[2][2];
            a[0][0] = *reinterpret_cast<const uint32_t*>(&Wh[ro * PK + ko]);
            a[0][1] = *reinterpret_cast<const uint32_t*>(&Wh[(ro + 8) * PK + ko]);
            a[0][2] = *reinterpret_cast<const uint32_t*>(&Wh[ro * PK + ko + 8]);
            a[0][3] = *reinterpret_cast<const uint32_t*>(&Wh[(ro + 8) * PK + ko + 8]);
            if (WS) {
                a[1][0] = *reinterpret_cast<const uint32_t*>(&Wl[ro * PK + ko]);
                a[1][1] = *reinterpret_cast<const uint32_t*>(&Wl[(ro + 8) * PK + ko]);
                a[1][2] = *reinterpret_cast<const uint32_t*>(&Wl[ro * PK + ko + 8]);
                a[1][3] = *reinterpret_cast<const uint32_t*>(&Wl[(ro + 8) * PK + ko + 8]);
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int tok = nt * 8 + g;
                b[0][0] = *reinterpret_cast<const uint32_t*>(&Xh[tok * PK + ko]);
                b[0][1] = *reinterpret_cast<const uint32_t*>(&Xh[tok * PK + ko + 8]);
                if (XS) {
                    b[1][0] = *reinterpret_cast<const uint32_t*>(&Xl[tok * PK + ko]);
                    b[1][1] = *reinterpret_cast<const uint32_t*>(&Xl[tok * PK + ko + 8]);
                }
                gb_mma16816(acc[nt], a[0], b[0]);
                if (XS) gb_mma16816(acc[nt], a[0], b[1]);
                if (WS) {
                    gb_mma16816(acc[nt], a[1], b[0]);
                    if (XS) gb_mma16816(acc[nt], a[1], b[1]);
                }
            }
        }
        __syncthreads();
    }

    // C fragment: c0,c1 -> weight row g, tokens 2q, 2q+1; c2,c3 -> weight row g+8.
    if constexpr (!ARG) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = nt * 8 + 2 * q + (j & 1);
                const int r = r0 + warp * 16 + g + ((j & 2) ? 8 : 0);
                if (t < B && r < rows) Yo[(size_t)t * rows + r] = acc[nt][j];
            }
    } else {
        float* Ys = reinterpret_cast<float*>(sh);  // [BT][64], aliases the staging buffer (free after the loop)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = nt * 8 + 2 * q + (j & 1);
                const int rr = warp * 16 + g + ((j & 2) ? 8 : 0);
                if (t < B) Ys[t * 64 + rr] = (r0 + rr < rows) ? acc[nt][j] : -INFINITY;
            }
        __syncthreads();
        if (tid < B) {
            float best = -INFINITY;
            int bi = -1;
            for (int r = 0; r < 64; ++r) {
                const float v = Ys[tid * 64 + r];
                if (v > best) { best = v; bi = r; }
            }
            pval[tid * gridDim.x + blockIdx.x] = best;
            pidx[tid * gridDim.x + blockIdx.x] = bi < 0 ? -1 : r0 + bi;
        }
    }
}

// Sums ks partial outputs: Y[i] = sum_z part[z * n + i], n = B * rows.
extern "C" __global__ void __launch_bounds__(256) gemm_b_splitk_reduce(const float* __restrict__ part, float* __restrict__ Y,
                                                                      int n, int ks) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float s = 0.f;
    for (int z = 0; z < ks; ++z) s += part[(size_t)z * n + i];
    Y[i] = s;
}

// Row-wise argmax of Y[B][rows] (block = token). Lowest index wins ties.
extern "C" __global__ void __launch_bounds__(256) gemm_b_rows_argmax(const float* __restrict__ Y, int rows, int* __restrict__ ids) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const float* y = Y + (size_t)t * rows;
    float best = -INFINITY;
    int bi = -1;
    for (int i = tid; i < rows; i += 256) {
        const float v = y[i];
        if (v > best) { best = v; bi = i; }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[tid] = best;
    si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float v2 = sv[tid + s];
            const int i2 = si[tid + s];
            if (v2 > sv[tid] || (v2 == sv[tid] && i2 >= 0 && i2 < si[tid])) {
                sv[tid] = v2;
                si[tid] = i2;
            }
        }
        __syncthreads();
    }
    if (tid == 0) ids[t] = si[0];
}

// =====================================================================================================================
// mma v2 (Q8_0, Q4_K, Q5_K, Q6_K). The mma weight operand is the exact integer q of each value (|q| <= 127, exact in
// f16). The block scale a and the K-quant minimum m act on the f32 partial sums of each k16 step:
//   w = a q - m,  Y[t][r] += sum_s ( a[r][s] * P[t][r][s] - m[r][s] * SX[t][s] ),
//   P = sum_{k in s} X[t][k] q[r][k],  SX = sum_{k in s} X[t][k]   (f32 on the staging side).
// X is split into f16 hi + lo (XS): two mma per k16 step instead of four (v1 split both operands). Staging: 256 values
// (one K-quant superblock; 8 Q8_0 blocks) of raw weight bytes per row by 16-byte cp.async, double buffered. X: 32
// values per substep, f32 from global with register prefetch, split to f16 in smem. Block = 128 threads, 64 rows.
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

template <int KIND> __host__ __device__ constexpr int gb_sbb() { return KIND == GB_Q8 ? 272 : KIND == GB_Q4 ? 144 : KIND == GB_Q5 ? 176 : 210; }
// 16-byte chunks staged per row and superblock (Q6_K: 210-byte superblocks are not 16-byte aligned; the window covers them).
template <int KIND> __host__ __device__ constexpr int gb_n16() { return KIND == GB_Q8 ? 17 : KIND == GB_Q4 ? 9 : KIND == GB_Q5 ? 11 : 15; }

// Exact integer weight q of value e (0..255) of a superblock at raw.
template <int KIND>
__device__ __forceinline__ int gb_qv(const uint8_t* raw, int e) {
    if constexpr (KIND == GB_Q8) {
        return (int)(int8_t)raw[(e >> 5) * 34 + 2 + (e & 31)];
    } else if constexpr (KIND == GB_Q4 || KIND == GB_Q5) {
        const int s = e >> 5, c = s >> 1, lo = e & 31;
        const uint8_t byte = raw[(KIND == GB_Q4 ? 16 : 48) + c * 32 + lo];
        int nib = (s & 1) ? (byte >> 4) : (byte & 15);
        if constexpr (KIND == GB_Q5) nib += ((raw[16 + lo] >> s) & 1) ? 16 : 0;
        return nib;
    } else {
        const int h = e >> 7, qq = (e >> 5) & 3, ll = e & 31;
        const uint8_t src = raw[h * 64 + (qq & 1) * 32 + ll];
        const int nib = (qq >> 1) ? (src >> 4) : (src & 15);
        return (nib | (((raw[128 + h * 32 + ll] >> (2 * qq)) & 3) << 4)) - 32;
    }
}

// Scale a and minimum m of the k16 step starting at value e (w = a * q - m for every value of the step).
template <int KIND>
__device__ __forceinline__ void gb_am(const uint8_t* raw, int e, float* a, float* m) {
    if constexpr (KIND == GB_Q8) {
        *a = gb_f16(raw + (e >> 5) * 34);
        *m = 0.f;
    } else if constexpr (KIND == GB_Q4 || KIND == GB_Q5) {
        const float d = gb_f16(raw), dmin = gb_f16(raw + 2);
        uint8_t sc, mn;
        gb_scale_min_k4(e >> 5, raw + 4, &sc, &mn);
        *a = d * (float)sc;
        *m = dmin * (float)mn;
    } else {
        const int h = e >> 7, qq = (e >> 5) & 3, ll16 = (e & 31) >> 4;
        *a = gb_f16(raw + 208) * (float)(int8_t)raw[192 + h * 8 + 2 * qq + ll16];
        *m = 0.f;
    }
}

template <int KIND, int BT, bool XS, bool ARG>
__device__ __forceinline__ void gb_mma2(const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
                                        float* __restrict__ pval, int* __restrict__ pidx, int rows, int K, int B) {
    constexpr int NT = BT / 8, PKX = 40;
    constexpr int NXI = (BT * 8 + 127) / 128;  // float4 activation slots per thread per substep (BT * 8 float4 in all)
    constexpr int SBB = gb_sbb<KIND>(), N16 = gb_n16<KIND>(), WSTR = 16 * N16 + 16;
    constexpr bool HAS_MIN = KIND == GB_Q4 || KIND == GB_Q5;
    __shared__ __align__(16) uint8_t wsm[2 * 64 * WSTR];          // [buf][row][raw superblock bytes]
    __shared__ __align__(16) __half xsm[2 * BT * PKX];            // [hi | lo][token][k within substep]
    __shared__ float sxs[HAS_MIN ? BT * 16 : 1];                  // [token][k16 step of the superblock] sums of X
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    const int r0 = blockIdx.x * 64;
    const int kper = K / gridDim.z, kbeg = blockIdx.z * kper;
    const int nsub = kper / 32, nsb = kper / 256, sb0 = kbeg / 256;
    float* Yo = Y + (size_t)blockIdx.z * B * rows;
    const size_t rbytes = gb_row_bytes<KIND>(K);
    const size_t wend = (size_t)rows * rbytes;

    // raw bytes of superblock sb (absolute index) of the 64 rows into buffer bi; OOB rows are zeroed
    auto load_w = [&](int sb, int bi) {
        for (int idx = tid; idx < 64 * N16; idx += 128) {
            const int r = idx / N16, j = idx - r * N16;
            uint8_t* dst = wsm + (bi * 64 + r) * WSTR + 16 * j;
            const int row = r0 + r;
            if (row >= rows) {
                *reinterpret_cast<int4*>(dst) = make_int4(0, 0, 0, 0);
                continue;
            }
            const size_t sbase = (size_t)row * rbytes + (size_t)sb * SBB;
            const size_t wbase = sbase & ~(size_t)15;
            if constexpr (KIND == GB_Q6) {
                if (16 * j >= (int)(sbase & 15) + SBB) continue;  // beyond the superblock: never read
                if (wbase + 16 * j + 16 > wend) {                 // last bytes of the tensor: byte-wise, bounded
                    for (int b = 0; b < 16; ++b) {
                        const size_t p = wbase + 16 * j + b;
                        dst[b] = p < wend ? W[p] : 0;
                    }
                    continue;
                }
            }
            cp_async16(dst, W + wbase + 16 * j);
        }
    };
    float4 xr[NXI];
    // activations of substep s (32 values of the split, all tokens): f32 registers
    auto load_x = [&](int s) {
        const int kb = kbeg + 32 * s;
        #pragma unroll
        for (int i = 0; i < NXI; ++i) {
            const int idx = tid + 128 * i, t = idx >> 3, q8 = idx & 7;
            xr[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (idx < BT * 8 && t < B) xr[i] = *reinterpret_cast<const float4*>(X + (size_t)t * K + kb + 4 * q8);
        }
    };
    auto store_x = [&](int s) {
        const int u = s & 7;
        #pragma unroll
        for (int i = 0; i < NXI; ++i) {
            const int idx = tid + 128 * i, t = idx >> 3, q8 = idx & 7;
            if (idx >= BT * 8) continue;  // BT = 8: the upper half of the block has no slot (uniform per warp)
            __half2 h0, h1, l0, l1;
            gb_split2(xr[i].x, xr[i].y, &h0, &l0);
            gb_split2(xr[i].z, xr[i].w, &h1, &l1);
            *reinterpret_cast<__half2*>(&xsm[t * PKX + 4 * q8]) = h0;
            *reinterpret_cast<__half2*>(&xsm[t * PKX + 4 * q8 + 2]) = h1;
            if (XS) {
                *reinterpret_cast<__half2*>(&xsm[BT * PKX + t * PKX + 4 * q8]) = l0;
                *reinterpret_cast<__half2*>(&xsm[BT * PKX + t * PKX + 4 * q8 + 2]) = l1;
            }
            if constexpr (HAS_MIN) {
                // the 8 lanes of a token hold its 32 values: lanes 0..3 -> k16 step 2u, lanes 4..7 -> 2u + 1
                float v = xr[i].x + xr[i].y + xr[i].z + xr[i].w;
                v += __shfl_xor_sync(0xffffffff, v, 1);
                v += __shfl_xor_sync(0xffffffff, v, 2);
                if ((q8 & 3) == 0) sxs[t * 16 + 2 * u + (q8 >> 2)] = v;
            }
        }
    };
    float acc[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[nt][j] = 0.f;

    // substep s: two k16 steps; weight rows of this warp: rA = 16 warp + g, rB = rA + 8
    auto compute = [&](int s, int cur) {
        const int u = s & 7, sbl = s >> 3;
        const int rA = warp * 16 + g, rB = rA + 8;
        const uint8_t* pA = wsm + (cur * 64 + rA) * WSTR;
        const uint8_t* pB = wsm + (cur * 64 + rB) * WSTR;
        if constexpr (KIND == GB_Q6) {
            const size_t sbA = (size_t)(r0 + rA) * rbytes + (size_t)(sb0 + sbl) * SBB;
            const size_t sbB = (size_t)(r0 + rB) * rbytes + (size_t)(sb0 + sbl) * SBB;
            pA += sbA & 15;
            pB += sbB & 15;
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int st = 2 * u + h;   // k16 step within the superblock
            const int e = 16 * st;      // its first value
            float aA, mA, aB, mB;
            gb_am<KIND>(pA, e, &aA, &mA);
            gb_am<KIND>(pB, e, &aB, &mB);
            const int kc = e + 2 * q;
            uint32_t a[4];
            {
                __half2 t0 = __floats2half2_rn((float)gb_qv<KIND>(pA, kc), (float)gb_qv<KIND>(pA, kc + 1));
                __half2 t1 = __floats2half2_rn((float)gb_qv<KIND>(pB, kc), (float)gb_qv<KIND>(pB, kc + 1));
                __half2 t2 = __floats2half2_rn((float)gb_qv<KIND>(pA, kc + 8), (float)gb_qv<KIND>(pA, kc + 9));
                __half2 t3 = __floats2half2_rn((float)gb_qv<KIND>(pB, kc + 8), (float)gb_qv<KIND>(pB, kc + 9));
                a[0] = *reinterpret_cast<uint32_t*>(&t0);
                a[1] = *reinterpret_cast<uint32_t*>(&t1);
                a[2] = *reinterpret_cast<uint32_t*>(&t2);
                a[3] = *reinterpret_cast<uint32_t*>(&t3);
            }
            const int kx = 16 * h + 2 * q;  // k offset of this lane's B fragment within the substep
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int tok = nt * 8 + g;
                uint32_t bh[2], bl[2] = {0u, 0u};
                bh[0] = *reinterpret_cast<const uint32_t*>(&xsm[tok * PKX + kx]);
                bh[1] = *reinterpret_cast<const uint32_t*>(&xsm[tok * PKX + kx + 8]);
                if (XS) {
                    bl[0] = *reinterpret_cast<const uint32_t*>(&xsm[BT * PKX + tok * PKX + kx]);
                    bl[1] = *reinterpret_cast<const uint32_t*>(&xsm[BT * PKX + tok * PKX + kx + 8]);
                }
                float P[4] = {0.f, 0.f, 0.f, 0.f};
                gb_mma16816(P, a, bh);
                if (XS) gb_mma16816(P, a, bl);
                acc[nt][0] += aA * P[0];
                acc[nt][1] += aA * P[1];
                acc[nt][2] += aB * P[2];
                acc[nt][3] += aB * P[3];
                if constexpr (HAS_MIN) {
                    const int t0 = nt * 8 + 2 * q;
                    const float x0 = sxs[t0 * 16 + st], x1 = sxs[(t0 + 1) * 16 + st];
                    acc[nt][0] -= mA * x0;
                    acc[nt][1] -= mA * x1;
                    acc[nt][2] -= mB * x0;
                    acc[nt][3] -= mB * x1;
                }
            }
        }
    };

    // Pipeline: superblock sbl lives in buffer sbl & 1 (issued one superblock ahead); X is single-buffered in smem
    // and prefetched into registers one substep ahead.
    load_w(sb0, 0);
    cp_async_commit();
    load_x(0);
    for (int s = 0; s < nsub; ++s) {
        if ((s & 7) == 0) {
            cp_async_wait_all();
            __syncthreads();
            if ((s >> 3) + 1 < nsb) load_w(sb0 + (s >> 3) + 1, ((s >> 3) + 1) & 1);
            cp_async_commit();
        }
        store_x(s);
        __syncthreads();
        if (s + 1 < nsub) load_x(s + 1);
        compute(s, (s >> 3) & 1);
        __syncthreads();
    }

    // C fragment: c0,c1 -> weight row g, tokens 2q, 2q+1; c2,c3 -> weight row g+8.
    if constexpr (!ARG) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = nt * 8 + 2 * q + (j & 1);
                const int r = r0 + warp * 16 + g + ((j & 2) ? 8 : 0);
                if (t < B && r < rows) Yo[(size_t)t * rows + r] = acc[nt][j];
            }
    } else {
        float* Ys = reinterpret_cast<float*>(wsm);  // [BT][64], aliases the weight buffer (free after the loop)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = nt * 8 + 2 * q + (j & 1);
                const int rr = warp * 16 + g + ((j & 2) ? 8 : 0);
                if (t < B) Ys[t * 64 + rr] = (r0 + rr < rows) ? acc[nt][j] : -INFINITY;
            }
        __syncthreads();
        if (tid < B) {
            float best = -INFINITY;
            int bi = -1;
            for (int r = 0; r < 64; ++r) {
                const float v = Ys[tid * 64 + r];
                if (v > best) { best = v; bi = r; }
            }
            pval[tid * gridDim.x + blockIdx.x] = best;
            pidx[tid * gridDim.x + blockIdx.x] = bi < 0 ? -1 : r0 + bi;
        }
    }
}

#define GB_MMA2_ENTRIES(NAME, KIND, BT) \
extern "C" __global__ void __launch_bounds__(128) gemm_b_mma##BT##_##NAME(const uint8_t* __restrict__ W, \
        const float* __restrict__ X, float* __restrict__ Y, int rows, int K, int B) { \
    gb_mma2<KIND, BT, true, false>(W, X, Y, nullptr, nullptr, rows, K, B); \
} \
extern "C" __global__ void __launch_bounds__(128) gemm_b_mmaf##BT##_##NAME(const uint8_t* __restrict__ W, \
        const float* __restrict__ X, float* __restrict__ Y, int rows, int K, int B) { \
    gb_mma2<KIND, BT, false, false>(W, X, Y, nullptr, nullptr, rows, K, B); \
} \
extern "C" __global__ void __launch_bounds__(128) gemm_b_mmaargmax##BT##_##NAME(const uint8_t* __restrict__ W, \
        const float* __restrict__ X, float* __restrict__ pval, int* __restrict__ pidx, int rows, int K, int B) { \
    gb_mma2<KIND, BT, true, true>(W, X, nullptr, pval, pidx, rows, K, B); \
}

#define GB_MMA2_ALL(NAME, KIND) \
    GB_MMA2_ENTRIES(NAME, KIND, 8) \
    GB_MMA2_ENTRIES(NAME, KIND, 16) \
    GB_MMA2_ENTRIES(NAME, KIND, 32) \
    GB_MMA2_ENTRIES(NAME, KIND, 64)

GB_MMA2_ALL(q8_0, GB_Q8)
GB_MMA2_ALL(q4_k, GB_Q4)
GB_MMA2_ALL(q5_k, GB_Q5)
GB_MMA2_ALL(q6_k, GB_Q6)

#define GB_MMA_ENTRIES(NAME, KIND, BT) \
extern "C" __global__ void __launch_bounds__(128) gemm_b_mma##BT##_##NAME(const uint8_t* __restrict__ W, \
        const float* __restrict__ X, float* __restrict__ Y, int rows, int K, int B) { \
    gb_mma<KIND, BT, true, true, false>(W, X, Y, nullptr, nullptr, rows, K, B); \
} \
extern "C" __global__ void __launch_bounds__(128) gemm_b_mmaf##BT##_##NAME(const uint8_t* __restrict__ W, \
        const float* __restrict__ X, float* __restrict__ Y, int rows, int K, int B) { \
    gb_mma<KIND, BT, false, false, false>(W, X, Y, nullptr, nullptr, rows, K, B); \
} \
extern "C" __global__ void __launch_bounds__(128) gemm_b_mmaargmax##BT##_##NAME(const uint8_t* __restrict__ W, \
        const float* __restrict__ X, float* __restrict__ pval, int* __restrict__ pidx, int rows, int K, int B) { \
    gb_mma<KIND, BT, true, true, true>(W, X, nullptr, pval, pidx, rows, K, B); \
}

#define GB_MMA_ALL(NAME, KIND) \
    GB_MMA_ENTRIES(NAME, KIND, 8) \
    GB_MMA_ENTRIES(NAME, KIND, 16) \
    GB_MMA_ENTRIES(NAME, KIND, 32) \
    GB_MMA_ENTRIES(NAME, KIND, 64)

GB_MMA_ALL(f32, GB_F32)
GB_MMA_ALL(bf16, GB_BF16)
