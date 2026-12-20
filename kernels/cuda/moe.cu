// Kernel family: moe. Entry points are extern "C" __global__ functions.
// Device-resident routed MoE (Qwen4-35B-A3B): router softmax + top-8 on device, expert GEMVs that read the
// selected expert ids from device memory (so no host readback between routing and expert FFN).
// Block layouts and dequantisation follow kernels/cuda/gemv_quant.cu (GGUF Q4_K / Q5_K definitions).
#include <stdint.h>
#include <cuda_fp16.h>

#define MOE_N_EXPERT 256
#define MOE_N_USED 8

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

__device__ __forceinline__ uint32_t ld32(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint32_t ld16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

// Block dots for one row of one expert, copied from kernels/cuda/gemv_quant.cu (keep in sync). Each returns the
// calling lane's partial sum; lane mapping: c = lane / 8, l0 = 4 * (lane % 8), see gemv_quant.cu.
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

__device__ __forceinline__ float dot_q6k(const uint8_t* __restrict__ wr, const float* x, int nb, int lane) {
    const int hsc = lane >> 4;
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

// Selected-expert GEMV. Pair p = blockIdx.y (token t = p / n_slots, slot k = p % n_slots) uses expert e = ids[p];
// its slice starts at byte e * expert_bytes (= rows * row_bytes(K)). y[p, r] = dot(W_e[r, :], x_p) with
// x_p = X[t] if x_per_pair == 0, or X[p] if x_per_pair == 1.
// Block = blockDim.x / 32 warps, one warp per output row (blockIdx.x * warps + warp). The pair's input vector is
// staged once per block into dynamic shared memory (K floats; the launch passes K * 4 bytes) and shared by all warps.
// Grid must cover every pair: gridDim.y = n_pairs.
#define SEL_KERNEL(NAME, DOT, BLK)                                                                              \
extern "C" __global__ void NAME(const uint8_t* __restrict__ W, const float* __restrict__ X,                    \
                                float* __restrict__ Y, const int* __restrict__ ids, int rows, int K,           \
                                int n_slots, int x_per_pair, unsigned long long expert_bytes) {                \
    extern __shared__ float xs[];                                                                               \
    const int p = blockIdx.y;                                                                                   \
    const int lane = threadIdx.x & 31;                                                                          \
    const float* xv = X + (size_t)(x_per_pair ? p : p / n_slots) * K;                                           \
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = xv[i];                                            \
    __syncthreads();                                                                                            \
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);                                        \
    if (row >= rows) return;                                                                                    \
    const int e = ids[p];                                                                                       \
    const int nb = K / 256;                                                                                     \
    const uint8_t* wr = W + (unsigned long long)e * expert_bytes + (size_t)row * nb * BLK;                      \
    float acc = DOT(wr, xs, nb, lane);                                                                          \
    acc = warp_sum(acc);                                                                                        \
    if (lane == 0) Y[(size_t)p * rows + row] = acc;                                                             \
}

SEL_KERNEL(moe_gemv_q4k_sel, dot_q4k, 144)
SEL_KERNEL(moe_gemv_q5k_sel, dot_q5k, 176)
SEL_KERNEL(moe_gemv_q6k_sel, dot_q6k, 210)

// Pointer-table variant of SEL_KERNEL for experts that are not at base + id * expert_bytes (expert cache slots, or
// host-mapped fallbacks). tab[p * 3 + proj] is the device address of the expert's tensor for projection `proj`
// (0 gate, 1 up, 2 down), written per (token, slot) pair on the device (cache_lookup). Same arithmetic as SEL_KERNEL,
// so the outputs are bitwise equal when tab points at the same bytes.
#define PTR_KERNEL(NAME, DOT, BLK)                                                                              \
extern "C" __global__ void NAME(const unsigned long long* __restrict__ tab, const float* __restrict__ X,      \
                                float* __restrict__ Y, int proj, int rows, int K, int n_slots, int x_per_pair) { \
    extern __shared__ float xs[];                                                                               \
    const int p = blockIdx.y;                                                                                   \
    const int lane = threadIdx.x & 31;                                                                          \
    const float* xv = X + (size_t)(x_per_pair ? p : p / n_slots) * K;                                           \
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = xv[i];                                            \
    __syncthreads();                                                                                            \
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);                                        \
    if (row >= rows) return;                                                                                    \
    const int nb = K / 256;                                                                                     \
    const uint8_t* wr = (const uint8_t*)tab[p * 3 + proj] + (size_t)row * nb * BLK;                            \
    float acc = DOT(wr, xs, nb, lane);                                                                          \
    acc = warp_sum(acc);                                                                                        \
    if (lane == 0) Y[(size_t)p * rows + row] = acc;                                                             \
}

PTR_KERNEL(moe_gemv_q4k_ptr, dot_q4k, 144)
PTR_KERNEL(moe_gemv_q5k_ptr, dot_q5k, 176)
PTR_KERNEL(moe_gemv_q6k_ptr, dot_q6k, 210)

// Router: one block (256 threads, one per expert) per token. Softmax over all 256 logits, top-8 by
// probability (ties: lower expert id first), weights renormalised by max(sum, 6.103515625e-5).
// logits [T, 256] f32 -> ids [T, 8] i32 (descending probability), wts [T, 8] f32 (sum to 1).
extern "C" __global__ void moe_route_top8(const float* __restrict__ logits, int* __restrict__ ids,
                                          float* __restrict__ wts) {
    __shared__ float red[MOE_N_EXPERT];
    __shared__ int redi[MOE_N_EXPERT];
    __shared__ float prob[MOE_N_EXPERT];
    int t = blockIdx.x;
    int e = threadIdx.x;
    float l = logits[t * MOE_N_EXPERT + e];

    red[e] = l;
    __syncthreads();
    for (int s = MOE_N_EXPERT / 2; s > 0; s >>= 1) {
        if (e < s) red[e] = fmaxf(red[e], red[e + s]);
        __syncthreads();
    }
    float mx = red[0];
    __syncthreads();

    float p = expf(l - mx);
    red[e] = p;
    __syncthreads();
    for (int s = MOE_N_EXPERT / 2; s > 0; s >>= 1) {
        if (e < s) red[e] += red[e + s];
        __syncthreads();
    }
    float sum = red[0];
    __syncthreads();
    float pr = p / sum;
    prob[e] = pr;

    bool chosen = false;
    for (int r = 0; r < MOE_N_USED; ++r) {
        red[e] = chosen ? -1.0f : pr;  // probabilities are > 0, so -1 never wins
        redi[e] = e;
        __syncthreads();
        for (int s = MOE_N_EXPERT / 2; s > 0; s >>= 1) {
            if (e < s) {
                float a = red[e], b = red[e + s];
                int ia = redi[e], ib = redi[e + s];
                if (b > a || (b == a && ib < ia)) {
                    red[e] = b;
                    redi[e] = ib;
                }
            }
            __syncthreads();
        }
        int win = redi[0];
        if (e == 0) {
            ids[t * MOE_N_USED + r] = win;
            wts[t * MOE_N_USED + r] = prob[win];
        }
        if (e == win) chosen = true;
        __syncthreads();
    }
    if (e == 0) {
        float s = 0.f;
        for (int r = 0; r < MOE_N_USED; ++r) s += wts[t * MOE_N_USED + r];
        s = fmaxf(s, 6.103515625e-5f);
        for (int r = 0; r < MOE_N_USED; ++r) wts[t * MOE_N_USED + r] /= s;
    }
}

// h[i] = silu(g[i]) * u[i]
extern "C" __global__ void moe_swiglu(const float* __restrict__ g, const float* __restrict__ u,
                                      float* __restrict__ h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float a = g[i];
        h[i] = a / (1.0f + expf(-a)) * u[i];
    }
}

// out[t, i] = sum_k wts[t, k] * down[t*n_slots + k, i] + sigmoid(sh_logit[t]) * sh[t, i]
// One block per token; threads stride over the d output features.
extern "C" __global__ void moe_combine(const float* __restrict__ down, const float* __restrict__ wts,
                                       const float* __restrict__ sh, const float* __restrict__ sh_logit,
                                       float* __restrict__ out, int d, int n_slots) {
    int t = blockIdx.x;
    float sig = 1.0f / (1.0f + expf(-sh_logit[t]));
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < n_slots; ++k)
            acc += wts[t * n_slots + k] * down[(size_t)(t * n_slots + k) * d + i];
        out[(size_t)t * d + i] = acc + sig * sh[(size_t)t * d + i];
    }
}


// Grouped per-expert GEMM (tensor cores): kernels/cuda/gemm.cu, registered with this module.
#include "gemm.cu"
