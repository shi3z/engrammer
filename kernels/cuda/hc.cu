// Kernel family: hc (hyper-connection, 4-stream residual). Entry points are extern "C" __global__ functions.
// Math and layout follow crates/model/src/hyperconnection.rs. Residual layout per token: [hc, n] stream-major.
// Matrix products (down/up projections) are not here: the Rust side calls the shared gemv kernels for them.
#include <cuda_runtime.h>

#define HC_BLOCK 256

__device__ __forceinline__ float hc_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float hc_silu(float x) { return x * hc_sigmoid(x); }

// out[t, s, c] = emb[t, c] for all s: broadcast the embedding into the hc streams.
extern "C" __global__ void hc_init(const float* __restrict__ emb, float* __restrict__ out,
                                   int T, int n, int hc) {
    long long total = (long long)T * hc * n;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        int c = (int)(i % n);
        long long t = i / ((long long)hc * n);
        out[i] = emb[t * n + c];
    }
}

// Grouped RMS norm, one block per (token t, stream s): xn[t,s,c] = x[t,s,c] * rsqrt(mean_c x^2 + eps) * gamma[s,c].
// grid = (hc, T), block = HC_BLOCK. gamma is [hc, n] f32.
extern "C" __global__ void hc_rms_norm(const float* __restrict__ x, const float* __restrict__ gamma,
                                       float* __restrict__ xn, int n, int hc, float eps) {
    __shared__ float red[HC_BLOCK / 32];
    int s = blockIdx.x;
    int t = blockIdx.y;
    long long base = ((long long)t * hc + s) * n;
    const float* row = x + base;

    float acc = 0.0f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        float v = row[c];
        acc += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float v = (lane < nw) ? red[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(red[0] / (float)n + eps);

    const float* g = gamma + (long long)s * n;
    float* o = xn + base;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        o[c] = row[c] * scale * g[c];
    }
}

// li is the output of the down projection, [T, li_stride] (li_stride = low_rank + hc with inject, low_rank without).
// lo[t, j] = silu(li[t, j] * inv_hc) for j < low_rank. If inject != NULL: inject[t, s] = li[t, low_rank + s] * inv_hc.
extern "C" __global__ void hc_down_split(const float* __restrict__ li, float* __restrict__ lo,
                                         float* __restrict__ inject, int T, int low_rank, int hc,
                                         int li_stride, int with_inject) {
    float inv = 1.0f / (float)hc;
    int width = low_rank + (with_inject ? hc : 0);
    long long total = (long long)T * width;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        int t = (int)(i / width);
        int j = (int)(i % width);
        float v = li[(long long)t * li_stride + j] * inv;
        if (j < low_rank) {
            lo[(long long)t * low_rank + j] = hc_silu(v);
        } else {
            inject[(long long)t * hc + (j - low_rank)] = v;
        }
    }
}

// mixed[t, c] = (1/hc) * sum_s xn[t,s,c] * sigmoid(gate[t,s,c]).  grid = (ceil(n/128), T), block = 128.
extern "C" __global__ void hc_gated_mean(const float* __restrict__ xn, const float* __restrict__ gate,
                                         float* __restrict__ mixed, int n, int hc) {
    int t = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        long long i = ((long long)t * hc + s) * n + c;
        acc += xn[i] * hc_sigmoid(gate[i]);
    }
    mixed[(long long)t * n + c] = acc / (float)hc;
}

// out[t, s, c] = x[t, s, c] + block[t, c] * 2 * sigmoid(inject[t, s]). out may alias x (elementwise).
extern "C" __global__ void hc_combine(const float* x, const float* __restrict__ block,
                                      const float* __restrict__ inject, float* out, int T, int n, int hc) {
    long long total = (long long)T * hc * n;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        int c = (int)(i % n);
        long long ts = i / n;
        int s = (int)(ts % hc);
        long long t = ts / hc;
        float w = 2.0f * hc_sigmoid(inject[t * hc + s]);
        out[i] = x[i] + block[t * n + c] * w;
    }
}
