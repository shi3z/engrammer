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

// Selected-expert GEMV, Q4_K weights. Pair p = blockIdx.y (token t = p / n_slots, slot k = p % n_slots)
// uses expert e = ids[p]; its slice starts at byte e * expert_bytes (= rows * row_bytes(K)).
// y[p, r] = dot(W_e[r, :], x_p) with x_p = X[t] if x_per_pair == 0, or X[p] if x_per_pair == 1.
// Warp per output row; lanes take the 32-value sub-blocks (b, s), 8 per 256-value super-block.
extern "C" __global__ void moe_gemv_q4k_sel(const uint8_t* __restrict__ W, const float* __restrict__ X,
                                            float* __restrict__ Y, const int* __restrict__ ids, int rows, int K,
                                            int n_slots, int x_per_pair, unsigned long long expert_bytes) {
    int p = blockIdx.y;
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int e = ids[p];
    int nb = K / 256;
    const uint8_t* wr = W + (unsigned long long)e * expert_bytes + (size_t)row * nb * 144;
    const float* xv = X + (size_t)(x_per_pair ? p : p / n_slots) * K;
    float acc = 0.f;
    for (int item = lane; item < nb * 8; item += 32) {
        int b = item >> 3, s = item & 7;
        const uint8_t* blk = wr + b * 144;
        float d = f16(blk), dmin = f16(blk + 2);
        uint8_t sc, m;
        scale_min_k4(s, blk + 4, &sc, &m);
        float ds = d * sc, mn = dmin * m;
        const uint8_t* q = blk + 16 + (s >> 1) * 32;
        const float* xb = xv + b * 256 + s * 32;
        float sum = 0.f;
        if (s & 1) {
            for (int l = 0; l < 32; ++l) sum += (ds * (q[l] >> 4) - mn) * xb[l];
        } else {
            for (int l = 0; l < 32; ++l) sum += (ds * (q[l] & 0xf) - mn) * xb[l];
        }
        acc += sum;
    }
    acc = warp_sum(acc);
    if (lane == 0) Y[(size_t)p * rows + row] = acc;
}

// Selected-expert GEMV, Q5_K weights (same contract as moe_gemv_q4k_sel; 176-byte super-blocks).
extern "C" __global__ void moe_gemv_q5k_sel(const uint8_t* __restrict__ W, const float* __restrict__ X,
                                            float* __restrict__ Y, const int* __restrict__ ids, int rows, int K,
                                            int n_slots, int x_per_pair, unsigned long long expert_bytes) {
    int p = blockIdx.y;
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int e = ids[p];
    int nb = K / 256;
    const uint8_t* wr = W + (unsigned long long)e * expert_bytes + (size_t)row * nb * 176;
    const float* xv = X + (size_t)(x_per_pair ? p : p / n_slots) * K;
    float acc = 0.f;
    for (int item = lane; item < nb * 8; item += 32) {
        int b = item >> 3, s = item & 7;
        const uint8_t* blk = wr + b * 176;
        float d = f16(blk), dmin = f16(blk + 2);
        uint8_t sc, m;
        scale_min_k4(s, blk + 4, &sc, &m);
        float ds = d * sc, mn = dmin * m;
        const uint8_t* qh = blk + 16;
        const uint8_t* q = blk + 48 + (s >> 1) * 32;
        const float* xb = xv + b * 256 + s * 32;
        int hb_bit = s;  // high bit of sub-block s is bit s of qh
        float sum = 0.f;
        if (s & 1) {
            for (int l = 0; l < 32; ++l) {
                int nib = (q[l] >> 4) + (((qh[l] >> hb_bit) & 1) ? 16 : 0);
                sum += (ds * nib - mn) * xb[l];
            }
        } else {
            for (int l = 0; l < 32; ++l) {
                int nib = (q[l] & 0xf) + (((qh[l] >> hb_bit) & 1) ? 16 : 0);
                sum += (ds * nib - mn) * xb[l];
            }
        }
        acc += sum;
    }
    acc = warp_sum(acc);
    if (lane == 0) Y[(size_t)p * rows + row] = acc;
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

// Selected-expert GEMV, Q6_K weights (210-byte super-blocks; same contract as moe_gemv_q4k_sel).
extern "C" __global__ void moe_gemv_q6k_sel(const uint8_t* __restrict__ W, const float* __restrict__ X,
                                            float* __restrict__ Y, const int* __restrict__ ids, int rows, int K,
                                            int n_slots, int x_per_pair, unsigned long long expert_bytes) {
    int p = blockIdx.y;
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int e = ids[p];
    int nb = K / 256;
    const uint8_t* wr = W + (unsigned long long)e * expert_bytes + (size_t)row * nb * 210;
    const float* xv = X + (size_t)(x_per_pair ? p : p / n_slots) * K;
    float acc = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = wr + b * 210;
        const uint8_t* ql_all = blk;
        const uint8_t* qh_all = blk + 128;
        const int8_t* sc_all = reinterpret_cast<const int8_t*>(blk + 192);
        float d = f16(blk + 208);
        const float* xb = xv + b * 256;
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
    if (lane == 0) Y[(size_t)p * rows + row] = acc;
}
