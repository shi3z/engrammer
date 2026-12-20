// Quantized GEMV: y[r] = sum_k dequant(W[r, k]) * x[k], W stays in its GGUF block format on the GPU.
// One warp computes one output row; lanes take successive blocks of the row and reduce with shuffles.
// Block layouts follow the GGUF/ggml definitions (see crates/quantization).
#include <stdint.h>
#include <cuda_fp16.h>

__device__ __forceinline__ float f16(const uint8_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, uint8_t* sc, uint8_t* m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// Q8_0: 34-byte blocks of 32 values (f16 d, 32 x int8)
extern "C" __global__ void gemv_q8_0(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                     float* __restrict__ y, int rows, int K) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int nb = K / 32;
    const uint8_t* wr = W + (size_t)row * nb * 34;
    float acc = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = wr + b * 34;
        float d = f16(blk);
        const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
        const float* xb = x + b * 32;
        float s = 0.f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) s += (float)q[j] * xb[j];
        acc += d * s;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Q4_K: 144-byte super-blocks of 256 values (f16 d, f16 dmin, 12 scale bytes, 128 nibble bytes)
extern "C" __global__ void gemv_q4_k(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                     float* __restrict__ y, int rows, int K) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int nb = K / 256;
    const uint8_t* wr = W + (size_t)row * nb * 144;
    float acc = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = wr + b * 144;
        float d = f16(blk), dmin = f16(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        const float* xb = x + b * 256;
        float s = 0.f;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            scale_min_k4(is, scales, &sc1, &m1);
            scale_min_k4(is + 1, scales, &sc2, &m2);
            float d1 = d * sc1, mn1 = dmin * m1, d2 = d * sc2, mn2 = dmin * m2;
            const uint8_t* q = qs + j / 2;
            for (int l = 0; l < 32; ++l) {
                s += (d1 * (q[l] & 0xf) - mn1) * xb[j + l];
                s += (d2 * (q[l] >> 4) - mn2) * xb[j + 32 + l];
            }
            is += 2;
        }
        acc += s;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Q5_K: 176-byte super-blocks (f16 d, f16 dmin, 12 scale bytes, 32 high-bit bytes, 128 nibble bytes)
extern "C" __global__ void gemv_q5_k(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                     float* __restrict__ y, int rows, int K) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int nb = K / 256;
    const uint8_t* wr = W + (size_t)row * nb * 176;
    float acc = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = wr + b * 176;
        float d = f16(blk), dmin = f16(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        const float* xb = x + b * 256;
        float s = 0.f;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            scale_min_k4(is, scales, &sc1, &m1);
            scale_min_k4(is + 1, scales, &sc2, &m2);
            float d1 = d * sc1, mn1 = dmin * m1, d2 = d * sc2, mn2 = dmin * m2;
            const uint8_t* ql = qs + j / 2;
            for (int l = 0; l < 32; ++l) {
                float v1 = d1 * ((ql[l] & 0xf) + ((qh[l] & u1) ? 16 : 0)) - mn1;
                float v2 = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - mn2;
                s += v1 * xb[j + l] + v2 * xb[j + 32 + l];
            }
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
        acc += s;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Q6_K: 210-byte super-blocks (128 low bytes, 64 high bytes, 16 int8 scales, f16 d)
extern "C" __global__ void gemv_q6_k(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                     float* __restrict__ y, int rows, int K) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int nb = K / 256;
    const uint8_t* wr = W + (size_t)row * nb * 210;
    float acc = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = wr + b * 210;
        const uint8_t* ql_all = blk;
        const uint8_t* qh_all = blk + 128;
        const int8_t* sc_all = reinterpret_cast<const int8_t*>(blk + 192);
        float d = f16(blk + 208);
        const float* xb = x + b * 256;
        float s = 0.f;
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = ql_all + half * 64;
            const uint8_t* qh = qh_all + half * 32;
            const int8_t* sc = sc_all + half * 8;
            int yo = half * 128;
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int q1 = ((ql[l] & 0xf) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                s += d * sc[is] * q1 * xb[yo + l];
                s += d * sc[is + 2] * q2 * xb[yo + l + 32];
                s += d * sc[is + 4] * q3 * xb[yo + l + 64];
                s += d * sc[is + 6] * q4 * xb[yo + l + 96];
            }
        }
        acc += s;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// F32 weights (router, norms): one warp per row.
extern "C" __global__ void gemv_f32(const float* __restrict__ W, const float* __restrict__ x,
                                    float* __restrict__ y, int rows, int K) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float* w = W + (size_t)row * K;
    float acc = 0.f;
    for (int k = lane; k < K; k += 32) acc += w[k] * x[k];
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// BF16 weights (indexer projections): bf16 is the high half of an f32.
extern "C" __global__ void gemv_bf16(const uint16_t* __restrict__ W, const float* __restrict__ x,
                                     float* __restrict__ y, int rows, int K) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint16_t* w = W + (size_t)row * K;
    float acc = 0.f;
    for (int k = lane; k < K; k += 32) {
        float wf = __uint_as_float(((uint32_t)w[k]) << 16);
        acc += wf * x[k];
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}
