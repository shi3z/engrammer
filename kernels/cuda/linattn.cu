// Kernel family: linattn. Entry points are extern "C" __global__ functions.
// Linear attention block (gated delta net) for Qwen4-35B-A3B; CPU reference: crates/model/src/linear_attention.rs.
// Shapes are fixed to the model: 16 key heads, 32 value heads, head_dim 128, conv kernel 4, 8192 conv channels.
//
// Buffers (all f32, token-major):
//   qkvz [T][12288]  projection output: pre-conv qkv (8192) | z (4096)
//   ba   [T][64]     projection output: beta_raw (32) | alpha (32)
//   beta, decay [T][32]
//   cv   [T][8192]   conv + silu output, then q/k L2-normalised in place (q 0..2048, k 2048..4096, v 4096..8192)
//   gated [T][4096]  rmsnorm(o) * ssm_norm * sigmoid(z), input of ssm_out
//   conv state [8192][3] (oldest first), recurrent state [32][128][128] with S[j][i] at j*128 + i (i = key index)

#include <cuda_runtime.h>
#include <math.h>

#define LA_S 128
#define LA_NV 32
#define LA_NK 16
#define LA_KD 2048
#define LA_CH 8192
#define LA_K 4
#define LA_QKVZ 12288
#define LA_BA 64
#define LA_VD 4096

__device__ __forceinline__ float la_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float la_softplus(float x) { return x > 20.0f ? x : logf(1.0f + expf(x)); }

// beta = sigmoid(beta_raw); decay = exp(softplus(alpha + dt_bias) * ssm_a). One thread per (token, value head).
extern "C" __global__ void linattn_gates(const float* __restrict__ ba, const float* __restrict__ dt_bias,
                                         const float* __restrict__ a, float* __restrict__ beta,
                                         float* __restrict__ decay, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * LA_NV) return;
    int t = idx / LA_NV, h = idx % LA_NV;
    const float* r = ba + (size_t)t * LA_BA;
    beta[idx] = la_sigmoid(r[h]);
    float g = la_softplus(r[LA_NV + h] + dt_bias[h]) * a[h];
    decay[idx] = expf(g);
}

// Causal depthwise conv (kernel 4) + silu. Input at time m < 0 comes from the conv state (hist[c][m + 3]).
// Reads the old state only; linattn_conv_state must run after this kernel.
extern "C" __global__ void linattn_conv(const float* __restrict__ qkvz, const float* __restrict__ hist,
                                        const float* __restrict__ w, float* __restrict__ cv, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * LA_CH) return;
    int t = idx / LA_CH, c = idx % LA_CH;
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < LA_K; ++j) {
        int m = t - (LA_K - 1) + j;
        float xv = m >= 0 ? qkvz[(size_t)m * LA_QKVZ + c] : hist[c * (LA_K - 1) + m + (LA_K - 1)];
        s += w[c * LA_K + j] * xv;
    }
    cv[idx] = s / (1.0f + expf(-s));
}

// Shift the conv state: the last 3 pre-conv inputs of the sequence (old state fills in when T < 3).
// One thread per channel; each thread reads its own channel's state before writing it.
extern "C" __global__ void linattn_conv_state(const float* __restrict__ qkvz, float* __restrict__ hist, int T) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= LA_CH) return;
    float old[3] = {hist[c * 3], hist[c * 3 + 1], hist[c * 3 + 2]};
    float nw[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        int m = T - 3 + k;
        nw[k] = m >= 0 ? qkvz[(size_t)m * LA_QKVZ + c] : old[m + 3];
    }
    hist[c * 3] = nw[0];
    hist[c * 3 + 1] = nw[1];
    hist[c * 3 + 2] = nw[2];
}

// q and k: x / sqrt(|x|^2 + eps) per 128-head. grid (T, 32): blockIdx.y < 16 is a q head, else a k head.
// Both live at offset blockIdx.y * 128 of cv.
extern "C" __global__ void __launch_bounds__(128) linattn_l2(float* __restrict__ cv, float eps, int T) {
    __shared__ float sb[4];
    int t = blockIdx.x, hd = blockIdx.y, j = threadIdx.x;
    float* p = cv + (size_t)t * LA_CH + hd * LA_S + j;
    float v = *p;
    float a = v * v;
    for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffff, a, o);
    if ((j & 31) == 0) sb[j >> 5] = a;
    __syncthreads();
    float ss = sb[0] + sb[1] + sb[2] + sb[3];
    *p = v / sqrtf(ss + eps);
}

// Gated delta rule for one value head per block, all tokens in sequence. Thread j owns row j of S_h (the
// 128 values S[j][0..128]) in registers for the whole call; q and k of the token are staged in shared memory.
// Per token (CPU order): S *= decay; r_j = (v_j - sum_i S[j][i] k_i) * beta; S[j][i] += k_i r_j;
// o_j = scale * sum_i S[j][i] q_i; then gated = o_j * rsqrt(mean(o^2) + eps) * norm_j * sigmoid(z_j).
extern "C" __global__ void __launch_bounds__(128) linattn_delta(const float* __restrict__ cv,
                                                               const float* __restrict__ decay,
                                                               const float* __restrict__ beta,
                                                               float* __restrict__ state,
                                                               const float* __restrict__ qkvz,
                                                               const float* __restrict__ norm,
                                                               float* __restrict__ gated, float eps, int T) {
    const int h = blockIdx.x;
    const int kh = h % LA_NK;
    const int j = threadIdx.x;
    __shared__ float sq[LA_S], sk[LA_S];
    __shared__ float sred[4];
    const float scale = 1.0f / sqrtf((float)LA_S);

    float row[LA_S];
    float* st = state + (size_t)h * LA_S * LA_S + j * LA_S;
#pragma unroll
    for (int i = 0; i < LA_S; ++i) row[i] = st[i];
    const float nj = norm[j];

    for (int t = 0; t < T; ++t) {
        const float* cvt = cv + (size_t)t * LA_CH;
        sq[j] = cvt[kh * LA_S + j];
        sk[j] = cvt[LA_KD + kh * LA_S + j];
        const float vj = cvt[2 * LA_KD + h * LA_S + j];
        const float dec = decay[t * LA_NV + h];
        const float bt = beta[t * LA_NV + h];
        __syncthreads();

        float sk_acc = 0.0f;
#pragma unroll
        for (int i = 0; i < LA_S; ++i) {
            row[i] *= dec;
            sk_acc += row[i] * sk[i];
        }
        const float r = (vj - sk_acc) * bt;
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < LA_S; ++i) {
            row[i] += sk[i] * r;
            o += row[i] * sq[i];
        }
        o *= scale;

        // rmsnorm over the 128 outputs of this head
        float oo = o * o;
        for (int off = 16; off > 0; off >>= 1) oo += __shfl_down_sync(0xffffffff, oo, off);
        if ((j & 31) == 0) sred[j >> 5] = oo;
        __syncthreads();
        float tot = sred[0] + sred[1] + sred[2] + sred[3];
        float rs = 1.0f / sqrtf(tot / (float)LA_S + eps);
        float zv = qkvz[(size_t)t * LA_QKVZ + LA_CH + h * LA_S + j];
        gated[(size_t)t * LA_VD + h * LA_S + j] = o * rs * nj * la_sigmoid(zv);
    }

#pragma unroll
    for (int i = 0; i < LA_S; ++i) st[i] = row[i];
}
