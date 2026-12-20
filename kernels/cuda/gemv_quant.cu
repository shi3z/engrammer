// Quantized GEMV: y[r] = sum_k dequant(W[r, k]) * x[k], W stays in its GGUF block format on the GPU.
// One warp computes one output row; the block dots below map the work of each super-block onto all 32 lanes
// (no idle lanes for short rows) and read each block header once. Blocks are block-format GGUF (see crates/quantization).
// The arithmetic (dequantisation formulas) is the GGUF one; only the mapping of values to lanes differs.
// moe.cu carries copies of dot_q4k / dot_q5k / dot_q6k for the selected-expert kernels: keep them in sync.
#include <stdint.h>
#include <cuda_fp16.h>

__device__ __forceinline__ float f16(const uint8_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

__device__ __forceinline__ uint32_t ld32(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint32_t ld16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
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

// Lane mapping shared by Q4_K and Q5_K (lane = 0..31, c = lane / 8, l0 = 4 * (lane % 8)):
// a super-block is 4 chunks of 64 values; chunk c = sub-blocks 2c (low nibbles) and 2c+1 (high nibbles), 32 values each.
// Lane (c, l0) owns the 4 quant bytes l0..l0+3 of chunk c, i.e. one aligned 32-bit word of the 128 quant bytes.
// Partial sums are kept per lane; the caller reduces with warp_sum.

// Q4_K: 144-byte super-blocks (f16 d, f16 dmin, 12 scale bytes, 128 nibble bytes). Returns this lane's partial dot.
__device__ __forceinline__ float dot_q4k(const uint8_t* __restrict__ wr, const float* x, int nb, int lane) {
    const int c = lane >> 3, l0 = 4 * (lane & 7);
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + b * 144;
        const float d = f16(blk), dmin = f16(blk + 2);
        uint8_t sc0, m0, sc1, m1;
        scale_min_k4(2 * c, blk + 4, &sc0, &m0);
        scale_min_k4(2 * c + 1, blk + 4, &sc1, &m1);
        const float d0 = d * sc0, mn0 = dmin * m0, d1 = d * sc1, mn1 = dmin * m1;
        const uint32_t w = ld32(blk + 16 + 4 * lane);
        const float* xb = x + b * 256 + 64 * c + l0;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int byte = (w >> (8 * t)) & 0xff;
            acc += (d0 * (byte & 0xf) - mn0) * xb[t];
            acc += (d1 * (byte >> 4) - mn1) * xb[32 + t];
        }
    }
    return acc;
}

// Q5_K: 176-byte super-blocks (f16 d, f16 dmin, 12 scale bytes, 32 high-bit bytes, 128 nibble bytes).
// High bit of sub-block s is bit s of the qh byte at the same position.
__device__ __forceinline__ float dot_q5k(const uint8_t* __restrict__ wr, const float* x, int nb, int lane) {
    const int c = lane >> 3, l0 = 4 * (lane & 7);
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + b * 176;
        const float d = f16(blk), dmin = f16(blk + 2);
        uint8_t sc0, m0, sc1, m1;
        scale_min_k4(2 * c, blk + 4, &sc0, &m0);
        scale_min_k4(2 * c + 1, blk + 4, &sc1, &m1);
        const float d0 = d * sc0, mn0 = dmin * m0, d1 = d * sc1, mn1 = dmin * m1;
        const uint32_t w = ld32(blk + 48 + 4 * lane);
        const uint32_t hw = ld32(blk + 16 + 4 * (lane & 7));
        const float* xb = x + b * 256 + 64 * c + l0;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int byte = (w >> (8 * t)) & 0xff;
            const int hb = (hw >> (8 * t)) & 0xff;
            const int lo = (byte & 0xf) + (((hb >> (2 * c)) & 1) ? 16 : 0);
            const int hi = (byte >> 4) + (((hb >> (2 * c + 1)) & 1) ? 16 : 0);
            acc += (d0 * lo - mn0) * xb[t];
            acc += (d1 * hi - mn1) * xb[32 + t];
        }
    }
    return acc;
}

// Q6_K: 210-byte super-blocks (128 low bytes, 64 high bytes, 16 int8 scales, f16 d). Blocks are only 2-byte aligned,
// so quant bytes are read individually. Lane l owns value l of each 32-value quarter: element e = half*128 + qq*32 + l,
// so all 32 lanes are busy for every super-block (also for K = 2048, i.e. 8 super-blocks per row).
__device__ __forceinline__ float dot_q6k(const uint8_t* __restrict__ wr, const float* x, int nb, int lane) {
    const int hsc = lane >> 4;  // is = l / 16 selects the scale pair
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + b * 210;
        const float d = f16(blk + 208);
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float* xb = x + b * 256 + lane;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t P = blk[h * 64 + lane], Q = blk[h * 64 + 32 + lane], H = blk[128 + h * 32 + lane];
            #pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                const uint8_t src = (qq & 1) ? Q : P;
                const int nib = (qq >> 1) ? (src >> 4) : (src & 0xf);
                const int q = (nib | (((H >> (2 * qq)) & 3) << 4)) - 32;
                const float dsc = d * sc[h * 8 + 2 * qq + hsc];
                acc += dsc * q * xb[h * 128 + qq * 32];
            }
        }
    }
    return acc;
}

// Q8_0: 34-byte blocks of 32 values (f16 d, 32 x int8). Lanes 8g..8g+7 take block 4i+g; lane j of the group
// takes the 4 values 4j..4j+3 (two 16-bit loads of the quant bytes, one float4 of x).
__device__ __forceinline__ float dot_q8_0(const uint8_t* __restrict__ wr, const float* x, int nb, int lane) {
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

// Q8_0: one warp per row.
extern "C" __global__ void gemv_q8_0(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                     float* __restrict__ y, int rows, int K) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int nb = K / 32;
    float acc = dot_q8_0(W + (size_t)row * nb * 34, x, nb, lane);
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Q4_K: one warp per row.
extern "C" __global__ void gemv_q4_k(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                     float* __restrict__ y, int rows, int K) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int nb = K / 256;
    float acc = dot_q4k(W + (size_t)row * nb * 144, x, nb, lane);
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Q5_K: one warp per row.
extern "C" __global__ void gemv_q5_k(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                     float* __restrict__ y, int rows, int K) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int nb = K / 256;
    float acc = dot_q5k(W + (size_t)row * nb * 176, x, nb, lane);
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Q6_K: one warp per row.
extern "C" __global__ void gemv_q6_k(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                     float* __restrict__ y, int rows, int K) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int nb = K / 256;
    float acc = dot_q6k(W + (size_t)row * nb * 210, x, nb, lane);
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
