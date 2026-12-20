// Kernel family: util. Entry points are extern "C" __global__ functions.
// PLE layer-1 block helpers (block of 256 threads; grid (hc, T): one block per (stream, token)).
#include <cuda_runtime.h>

__device__ __forceinline__ float block_sum_256(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < 8) ? red[lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    float r = red[0];
    __syncthreads();
    return r;
}

// y[t, s*n + d] = x[t, s*n + d] / sqrt(mean_d x[t, s*n + d]^2 + eps) * w[s*n + d]
// x, y: T x (hc*n) row-major. w: hc*n. Grid (hc, T), block 256.
extern "C" __global__ void util_rms_grouped(const float* __restrict__ x, const float* __restrict__ w,
                                            float* __restrict__ y, int n, int hc, float eps) {
    __shared__ float red[8];
    int s = blockIdx.x, t = blockIdx.y;
    long base = ((long)t * hc + s) * n;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < n; d += blockDim.x) {
        float v = x[base + d];
        ss += v * v;
    }
    ss = block_sum_256(ss, red);
    float scale = 1.0f / sqrtf(ss / (float)n + eps);
    for (int d = threadIdx.x; d < n; d += blockDim.x)
        y[base + d] = x[base + d] * scale * w[s * n + d];
}

// Gate of the PLE block. key_n, q_n: T x (hc*n) (already normalised). value: T x n.
// sc = dot(key_n[t,s,:], q_n[t,s,:]) * inv_sqrt; gate = sigmoid(sign(sc) * sqrt(max(|sc|, 1e-6)));
// gated[t, s*n + d] = value[t, d] * gate. Grid (hc, T), block 256.
extern "C" __global__ void util_ple_gate_mul(const float* __restrict__ key_n, const float* __restrict__ q_n,
                                             const float* __restrict__ value, float* __restrict__ gated,
                                             int n, int hc, float inv_sqrt) {
    __shared__ float red[8];
    int s = blockIdx.x, t = blockIdx.y;
    long base = ((long)t * hc + s) * n;
    float dot = 0.0f;
    for (int d = threadIdx.x; d < n; d += blockDim.x) dot += key_n[base + d] * q_n[base + d];
    dot = block_sum_256(dot, red);
    float sc = dot * inv_sqrt;
    float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
    float g = 1.0f / (1.0f + expf(-(sgn * mag)));
    for (int d = threadIdx.x; d < n; d += blockDim.x) gated[base + d] = value[(long)t * n + d] * g;
}

// Depthwise causal conv over ext (rows: (K-1)*dil history rows, then T current rows; each row hd floats),
// out[t, c] = sum_k w[c*K + k] * ext[(t + k*dil), c]; hidden[t, c] += gated[t, c] + silu(out).
// Thread per (t, c).
extern "C" __global__ void util_ple_conv(const float* __restrict__ ext, const float* __restrict__ w,
                                         const float* __restrict__ gated, float* __restrict__ hidden,
                                         int hd, int K, int dil, int T) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)T * hd) return;
    int t = (int)(idx / hd), c = (int)(idx % hd);
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += w[c * K + k] * ext[((long)(t + k * dil)) * hd + c];
    float silu = acc / (1.0f + expf(-acc));
    hidden[idx] = hidden[idx] + (gated[idx] + silu);
}
