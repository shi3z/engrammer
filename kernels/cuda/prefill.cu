// Kernel family: prefill. Entry points are extern "C" __global__ functions.
// Quantized GEMM over a tile of tokens: Y[T][rows] = X[T][K] * W^T, W in GGUF block format (Q8_0, Q4_K, Q5_K, Q6_K).
// Dequantisation formulas are the ones of gemv_quant.cu (same block layouts), indexed by element instead of lane.
//
// Tiling: a block owns BR = 64 weight rows and BT = 32 tokens and walks K in chunks of KC = 128 values.
//   Ws[k][row]  (transposed, row fastest) holds the dequantised weights of the chunk (f32, 32 KB);
//   Xs[t][k]    holds the activations of the chunk (f32, 16 KB).
// Each weight segment (32 consecutive k of one row) is dequantised exactly once per block, then reused by all
// 32 tokens. The compute thread (tx = tid & 15, ty = tid >> 4) owns rows tx + 16 i (i < 4) and tokens 2 ty, 2 ty + 1.
// Requirements (checked by the Rust wrapper): rows % 64 == 0, K % 128 == 0 (K % 256 == 0 for the K-quants).
// Launch: grid (rows / 64, ceil(T / 32)), block 256, no dynamic shared memory.
#include <stdint.h>
#include <cuda_fp16.h>

#define PF_BR 64
#define PF_BT 32
#define PF_KC 128

__device__ __forceinline__ float pf_f16(const uint8_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

__device__ __forceinline__ void pf_scale_min_k4(int j, const uint8_t* q, uint8_t* sc, uint8_t* m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Dequantise the 32 values k0..k0+31 (k0 % 32 == 0) of one row of Q8_0 weights (34-byte blocks).
__device__ __forceinline__ void pf_seg_q8_0(const uint8_t* __restrict__ row, int k0, float* out, int stride) {
    const uint8_t* blk = row + (size_t)(k0 >> 5) * 34;
    const float d = pf_f16(blk);
    #pragma unroll
    for (int i = 0; i < 32; ++i) out[i * stride] = d * (float)(int8_t)blk[2 + i];
}

// Q4_K: 144-byte super-blocks (f16 d, f16 dmin, 12 scale bytes, 128 nibble bytes). Sub-block s = e / 32 of a
// super-block: chunk c = s / 2 holds sub-block 2c in the low nibbles and 2c+1 in the high nibbles of qs[c*32 + l].
__device__ __forceinline__ void pf_seg_q4k(const uint8_t* __restrict__ row, int k0, float* out, int stride) {
    const uint8_t* blk = row + (size_t)(k0 >> 8) * 144;
    const int e0 = k0 & 255;
    const int s = e0 >> 5, c = s >> 1, hi = s & 1;
    const float d = pf_f16(blk), dmin = pf_f16(blk + 2);
    uint8_t sc, m;
    pf_scale_min_k4(s, blk + 4, &sc, &m);
    const float ds = d * sc, mn = dmin * m;
    const uint8_t* qs = blk + 16 + c * 32;
    #pragma unroll
    for (int l = 0; l < 32; ++l) {
        const int nib = hi ? (qs[l] >> 4) : (qs[l] & 0xf);
        out[l * stride] = ds * nib - mn;
    }
}

// Q5_K: 176-byte super-blocks (f16 d, f16 dmin, 12 scale bytes, 32 high-bit bytes, 128 nibble bytes).
// High bit of sub-block s is bit s of qh[l].
__device__ __forceinline__ void pf_seg_q5k(const uint8_t* __restrict__ row, int k0, float* out, int stride) {
    const uint8_t* blk = row + (size_t)(k0 >> 8) * 176;
    const int e0 = k0 & 255;
    const int s = e0 >> 5, c = s >> 1, hi = s & 1;
    const float d = pf_f16(blk), dmin = pf_f16(blk + 2);
    uint8_t sc, m;
    pf_scale_min_k4(s, blk + 4, &sc, &m);
    const float ds = d * sc, mn = dmin * m;
    const uint8_t* qs = blk + 48 + c * 32;
    const uint8_t* qh = blk + 16;
    #pragma unroll
    for (int l = 0; l < 32; ++l) {
        const int nib = hi ? (qs[l] >> 4) : (qs[l] & 0xf);
        const int bit = (qh[l] >> s) & 1;
        out[l * stride] = ds * (nib + (bit ? 16 : 0)) - mn;
    }
}

// Q6_K: 210-byte super-blocks (128 low bytes, 64 high bytes, 16 int8 scales, f16 d).
// Element e = h * 128 + qq * 32 + l: low 4 bits from ql[h*64 + (qq&1)*32 + l] (high nibble if qq >= 2),
// high 2 bits from qh[h*32 + l] bits 2qq..2qq+1, scale sc[h*8 + 2qq + l/16].
__device__ __forceinline__ void pf_seg_q6k(const uint8_t* __restrict__ row, int k0, float* out, int stride) {
    const uint8_t* blk = row + (size_t)(k0 >> 8) * 210;
    const int e0 = k0 & 255;
    const int h = e0 >> 7, qq = (e0 >> 5) & 3;
    const float d = pf_f16(blk + 208);
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    const uint8_t* ql = blk + h * 64 + (qq & 1) * 32;
    const uint8_t* qh = blk + 128 + h * 32;
    #pragma unroll
    for (int l = 0; l < 32; ++l) {
        const uint8_t src = ql[l];
        const int nib = (qq >> 1) ? (src >> 4) : (src & 0xf);
        const int q = (nib | (((qh[l] >> (2 * qq)) & 3) << 4)) - 32;
        out[l * stride] = d * sc[h * 8 + 2 * qq + (l >> 4)] * q;
    }
}

// Shared body for the four kinds. SEG dequantises one 32-value segment; wbytes is the row size in bytes.
template <void (*SEG)(const uint8_t*, int, float*, int)>
__device__ __forceinline__ void pf_gemm_body(const uint8_t* __restrict__ W, const float* __restrict__ X,
                                             float* __restrict__ Y, int rows, int K, int T, size_t row_bytes) {
    __shared__ __align__(16) float Ws[PF_KC * PF_BR];  // [k][row]
    __shared__ __align__(16) float Xs[PF_BT * PF_KC];  // [t][k]
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int r0 = blockIdx.x * PF_BR;
    const int t0 = blockIdx.y * PF_BT;

    float acc[2][4];
    #pragma unroll
    for (int j = 0; j < 2; ++j)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;

    // dequant task: row (tid & 63), segment (tid >> 6) in 0..3 of the 128-value chunk
    const int drow = tid & 63, dseg = tid >> 6;
    const uint8_t* wrow = W + (size_t)(r0 + drow) * row_bytes;

    for (int kc = 0; kc < K; kc += PF_KC) {
        // X tile: 32 tokens x 128 values, float4 loads, zero beyond T
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 256;  // 0..1023 float4 slots
            const int tt = idx >> 5, q4 = idx & 31;
            const int t = t0 + tt;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < T) v = *reinterpret_cast<const float4*>(X + (size_t)t * K + kc + q4 * 4);
            *reinterpret_cast<float4*>(&Xs[tt * PF_KC + q4 * 4]) = v;
        }
        // weight segment: 32 values of row drow starting at kc + 32 dseg
        if (r0 + drow < rows) {
            SEG(wrow, kc + 32 * dseg, &Ws[(32 * dseg) * PF_BR + drow], PF_BR);
        } else {
            #pragma unroll
            for (int l = 0; l < 32; ++l) Ws[(32 * dseg + l) * PF_BR + drow] = 0.f;
        }
        __syncthreads();

        #pragma unroll 8
        for (int kk = 0; kk < PF_KC; ++kk) {
            const float x0 = Xs[(2 * ty) * PF_KC + kk];
            const float x1 = Xs[(2 * ty + 1) * PF_KC + kk];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float w = Ws[kk * PF_BR + tx + 16 * i];
                acc[0][i] += x0 * w;
                acc[1][i] += x1 * w;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int t = t0 + 2 * ty + j;
        if (t >= T) continue;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = r0 + tx + 16 * i;
            if (r < rows) Y[(size_t)t * rows + r] = acc[j][i];
        }
    }
}

// Y[t][r] = sum_k X[t][k] * dequant(W[r][k]). Grid (rows / 64, ceil(T / 32)), block 256.
extern "C" __global__ void __launch_bounds__(256) prefill_gemm_q8_0(const uint8_t* __restrict__ W, const float* __restrict__ X,
                                                                   float* __restrict__ Y, int rows, int K, int T) {
    pf_gemm_body<pf_seg_q8_0>(W, X, Y, rows, K, T, (size_t)(K / 32) * 34);
}

extern "C" __global__ void __launch_bounds__(256) prefill_gemm_q4_k(const uint8_t* __restrict__ W, const float* __restrict__ X,
                                                                   float* __restrict__ Y, int rows, int K, int T) {
    pf_gemm_body<pf_seg_q4k>(W, X, Y, rows, K, T, (size_t)(K / 256) * 144);
}

extern "C" __global__ void __launch_bounds__(256) prefill_gemm_q5_k(const uint8_t* __restrict__ W, const float* __restrict__ X,
                                                                   float* __restrict__ Y, int rows, int K, int T) {
    pf_gemm_body<pf_seg_q5k>(W, X, Y, rows, K, T, (size_t)(K / 256) * 176);
}

extern "C" __global__ void __launch_bounds__(256) prefill_gemm_q6_k(const uint8_t* __restrict__ W, const float* __restrict__ X,
                                                                   float* __restrict__ Y, int rows, int K, int T) {
    pf_gemm_body<pf_seg_q6k>(W, X, Y, rows, K, T, (size_t)(K / 256) * 210);
}
