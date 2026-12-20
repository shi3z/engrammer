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
// Requirements (checked by the Rust wrapper): K % 256 == 0 for the K-quants, K % 64 == 0 otherwise.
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
__device__ __forceinline__ void gb_small_row(const uint8_t* __restrict__ wr, const float* __restrict__ X, int K, int B,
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
                        const float4 xv = *reinterpret_cast<const float4*>(X + (size_t)bb * K + b * 32 + 4 * j);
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
                    const float* xb = X + (size_t)bb * K + b * 256 + 64 * c + l0;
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
                        if (bb < B) acc[bb] += dsc * X[(size_t)bb * K + b * 256 + h * 128 + qq * 32 + lane];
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
                if (bb < B) acc[bb] += w * X[(size_t)bb * K + k];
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
    gb_small_row<KIND, BM>(W + (size_t)row * gb_row_bytes<KIND>(K), X, K, B, lane, acc);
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

// =====================================================================================================================
// mma path: block = 4 warps (128 threads) owns 64 weight rows; warp w owns rows 16w..16w+15 and all BT tokens.
// mma.sync.m16n8k16 (row.col, f16 inputs, f32 accumulators): M = weight rows, N = tokens, K = 16 values of the chunk.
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

GB_MMA_ALL(q8_0, GB_Q8)
GB_MMA_ALL(q4_k, GB_Q4)
GB_MMA_ALL(q5_k, GB_Q5)
GB_MMA_ALL(q6_k, GB_Q6)
GB_MMA_ALL(f32, GB_F32)
GB_MMA_ALL(bf16, GB_BF16)
