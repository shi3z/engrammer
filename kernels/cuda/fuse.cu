// Kernel family: fuse. Fused forms of decode-path kernel sequences. Each one performs the same arithmetic, in the same
// order, as the unfused kernels it replaces (hc.cu, moe.cu, gemv_quant.cu), so outputs are expected to match them
// exactly. Equality is checked in crates/gpu/tests/graph_gpu.rs. Entry points are extern "C" __global__ functions.

#include <cuda_runtime.h>

#define FUSE_N_EXPERT 256
#define FUSE_N_USED 8
#define FUSE_BLOCK 256

__device__ __forceinline__ float fuse_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float fuse_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// Block-wide sum of `acc` (block = FUSE_BLOCK threads); every thread gets the total. `red` has FUSE_BLOCK/32 floats.
__device__ __forceinline__ float fuse_block_sum(float acc, float* red) {
    acc = fuse_warp_sum(acc);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    float v = (lane < (FUSE_BLOCK >> 5)) ? red[lane] : 0.0f;
    v = fuse_warp_sum(v);
    __syncthreads();
    return v;
}

// Fusion 1: hc_combine followed by the hc_rms_norm of the next hc_mix.
//   out[t,s,c] = x[t,s,c] + block[t,c] * 2 * sigmoid(inject[t,s])          (hc_combine; out may alias x)
//   xn[t,s,c]  = out[t,s,c] * rsqrt(mean_c out^2 + eps) * gamma[s,c]        (hc_rms_norm of out)
// One block per (stream s, token t): grid = (hc, T), block = FUSE_BLOCK. Replaces 2 launches with 1.
// Reduction order is the one of hc_rms_norm (hc.cu) so the normalised rows match it bit for bit.
extern "C" __global__ void __launch_bounds__(FUSE_BLOCK)
fuse_hc_combine_rms_norm(const float* x, const float* __restrict__ block, const float* __restrict__ inject,
                         float* out, const float* __restrict__ gamma, float* __restrict__ xn,
                         int n, int hc, float eps) {
    __shared__ float red[FUSE_BLOCK / 32];
    int s = blockIdx.x;
    int t = blockIdx.y;
    long long base = ((long long)t * hc + s) * n;
    float w = 2.0f * fuse_sigmoid(inject[t * hc + s]);
    const float* bl = block + (long long)t * n;

    float acc = 0.0f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        float v = x[base + c] + bl[c] * w;
        out[base + c] = v;
        acc += v * v;
    }
    float tot = fuse_block_sum(acc, red);
    float scale = rsqrtf(tot / (float)n + eps);
    const float* g = gamma + (long long)s * n;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        // same thread wrote out[base + c] above, so this read needs no barrier even when out aliases x
        xn[base + c] = out[base + c] * scale * g[c];
    }
}

// Fusion 2: MoE router. The F32 router GEMV (gemv_f32 numerics: one warp per expert row, lanes stride over k, xor
// warp reduction) followed by the softmax over 256, top-8 (lower id first on ties) and renormalisation of
// moe_route_top8. Grid = (256 / 8, T), block = 256: block b computes rows 8b..8b+7 and writes its logits. The last
// block of each token (atomic ticket, last-block pattern) does the softmax and top-8 and resets its ticket, so the
// kernel is self-resetting under graph replay. `counter` is T u32 values that must be zero before the first use.
// Replaces 2 launches with 1; logits stay in `logits` [T, 256] scratch.
#define FUSE_ROUTE_BLOCKS (FUSE_N_EXPERT / 8)
extern "C" __global__ void __launch_bounds__(FUSE_BLOCK)
fuse_moe_route(const float* __restrict__ W, const float* __restrict__ x, int k,
               float* __restrict__ logits, unsigned int* counter, int* __restrict__ ids, float* __restrict__ wts) {
    __shared__ float red[FUSE_N_EXPERT];
    __shared__ int redi[FUSE_N_EXPERT];
    __shared__ float prob[FUSE_N_EXPERT];
    __shared__ float wv[FUSE_BLOCK / 32];
    __shared__ int wi[FUSE_BLOCK / 32];
    __shared__ int amLast;
    int t = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * 8 + warp;
    const float* xt = x + (long long)t * k;
    const float* w = W + (long long)e * k;
    float acc = 0.f;
    for (int kk = lane; kk < k; kk += 32) acc += w[kk] * xt[kk];
    acc = fuse_warp_sum(acc);
    if (lane == 0) logits[t * FUSE_N_EXPERT + e] = acc;

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int prev = atomicAdd(&counter[t], 1u);
        amLast = (prev == FUSE_ROUTE_BLOCKS - 1);
        if (amLast) counter[t] = 0u;  // reset for the next step (graph replay)
    }
    __syncthreads();
    if (!amLast) return;
    __threadfence();

    // last block for token t: softmax over the 256 logits, then top-8 by probability
    e = threadIdx.x;
    float l = __ldcg(&logits[t * FUSE_N_EXPERT + e]);
    float m = l;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (lane == 0) wv[warp] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float mm = wv[0];
        for (int i = 1; i < FUSE_BLOCK / 32; ++i) mm = fmaxf(mm, wv[i]);
        red[0] = mm;
    }
    __syncthreads();
    float mx = red[0];
    __syncthreads();

    float p = expf(l - mx);
    float ps = fuse_warp_sum(p);
    if (lane == 0) wv[warp] = ps;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.f;
        for (int i = 0; i < FUSE_BLOCK / 32; ++i) sum += wv[i];
        red[0] = sum;
    }
    __syncthreads();
    float sum = red[0];
    __syncthreads();
    float pr = p / sum;
    prob[e] = pr;

    // top-8: each round a warp argmax (value, then lower index), then the 8 warp winners are compared in index order
    bool chosen = false;
    for (int r = 0; r < FUSE_N_USED; ++r) {
        float v = chosen ? -1.0f : pr;  // probabilities are > 0, so -1 never wins
        int vi = e;
        for (int o = 16; o > 0; o >>= 1) {
            float b = __shfl_xor_sync(0xffffffff, v, o);
            int ib = __shfl_xor_sync(0xffffffff, vi, o);
            if (b > v || (b == v && ib < vi)) { v = b; vi = ib; }
        }
        if (lane == 0) { wv[warp] = v; wi[warp] = vi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bv = wv[0];
            int bi = wi[0];
            for (int i = 1; i < FUSE_BLOCK / 32; ++i) {
                if (wv[i] > bv || (wv[i] == bv && wi[i] < bi)) { bv = wv[i]; bi = wi[i]; }
            }
            redi[0] = bi;
        }
        __syncthreads();
        int win = redi[0];
        if (threadIdx.x == 0) {
            ids[t * FUSE_N_USED + r] = win;
            wts[t * FUSE_N_USED + r] = prob[win];
        }
        if (e == win) chosen = true;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int r = 0; r < FUSE_N_USED; ++r) s += wts[t * FUSE_N_USED + r];
        s = fmaxf(s, 6.103515625e-5f);
        for (int r = 0; r < FUSE_N_USED; ++r) wts[t * FUSE_N_USED + r] /= s;
    }
}

// Fusion 3: shared-expert sigmoid gate inside moe_combine. sh_logit[t] = dot(gate_w, xmix[t]) (the F32 GEMV of
// ffn_gate_inp_shexp, gemv_f32 order: warp 0 lanes stride over k, warp reduction) and then the moe_combine formula:
//   out[t,i] = sum_k wts[t,k] * down[t*n_slots+k, i] + sigmoid(sh_logit[t]) * sh[t,i]
// grid = T, block = 256. Replaces 1 GEMV launch per token (the gate GEMV) with no extra launch.
extern "C" __global__ void __launch_bounds__(FUSE_BLOCK)
fuse_moe_combine_gate(const float* __restrict__ down, const float* __restrict__ wts, const float* __restrict__ sh,
                      const float* __restrict__ gate_w, const float* __restrict__ xmix, float* __restrict__ out,
                      int d, int n_slots) {
    __shared__ float sig_s;
    int t = blockIdx.x;
    if (threadIdx.x < 32) {
        float acc = 0.f;
        const float* xt = xmix + (long long)t * d;
        for (int k = threadIdx.x; k < d; k += 32) acc += gate_w[k] * xt[k];
        acc = fuse_warp_sum(acc);
        if (threadIdx.x == 0) sig_s = fuse_sigmoid(acc);
    }
    __syncthreads();
    float sig = sig_s;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < n_slots; ++k)
            acc += wts[t * n_slots + k] * down[(size_t)(t * n_slots + k) * d + i];
        out[(size_t)t * d + i] = acc + sig * sh[(size_t)t * d + i];
    }
}
