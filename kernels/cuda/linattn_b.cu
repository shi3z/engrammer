// Kernel family: linattn_b. Batched decode (T = 1) of the linear attention block for B sequences in two launches.
// Per-sequence arithmetic is that of linattn.cu (decode path), so each row equals the single-sequence result.
// Sequence state is reached through pointer tables (u64 device pointers, one per sequence):
//   conv_tbl[b] -> conv state [8192][3] f32 (oldest first)
//   rec_tbl[b]  -> recurrent state [32][128][128] f32, S[j][i] at h*16384 + j*128 + i
// Projections (computed by the batched GEMM): qkvz [B][12288] = qkv 8192 | z 4096; ba [B][64] = beta_raw 32 | alpha 32.
// Output: gated [B][4096] (input of ssm_out; the caller applies ssm_out).
// Weights: conv_w [8192][4] (w[c*4+j]), a [32], dt_bias [32], norm [128].

#include <cuda_runtime.h>
#include <math.h>

#define LB_S 128
#define LB_NV 32
#define LB_NK 16
#define LB_KD 2048
#define LB_CH 8192
#define LB_QKVZ 12288
#define LB_BA 64
#define LB_VD 4096

__device__ __forceinline__ float lb_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float lb_softplus(float x) { return x > 20.0f ? x : logf(1.0f + expf(x)); }

// grid: ceil(B * 8192 / 256), block 256. Thread (b, c): depthwise causal conv over [hist0, hist1, hist2, x] with
// x = qkvz[b][c] (silu), then shift the sequence's conv state to [hist1, hist2, x].
extern "C" __global__ void linattn_b_conv(const float* __restrict__ qkvz,
                                          const unsigned long long* __restrict__ conv_tbl,
                                          const float* __restrict__ w, float* __restrict__ cv, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * LB_CH) return;
    int b = idx / LB_CH, c = idx % LB_CH;
    float* hist = (float*)(conv_tbl[b]) + c * 3;
    float x0 = hist[0], x1 = hist[1], x2 = hist[2];
    float x3 = qkvz[(size_t)b * LB_QKVZ + c];
    float s = 0.0f;
    s += w[c * 4 + 0] * x0;
    s += w[c * 4 + 1] * x1;
    s += w[c * 4 + 2] * x2;
    s += w[c * 4 + 3] * x3;
    cv[idx] = s / (1.0f + expf(-s));
    hist[0] = x1;
    hist[1] = x2;
    hist[2] = x3;
}

// grid (32 value heads, B), block 128. Block (h, b): gates for head h, L2 normalisation of key head h % 16 (q and k),
// then the gated delta rule on the sequence's 128x128 state for head h (thread j owns row j in registers), output
// gated = rmsnorm(o) * norm * sigmoid(z) into gated[b][h*128 + j].
extern "C" __global__ void __launch_bounds__(128) linattn_b_delta(const float* __restrict__ cv,
                                                                 const float* __restrict__ qkvz,
                                                                 const float* __restrict__ ba,
                                                                 const float* __restrict__ dt_bias,
                                                                 const float* __restrict__ a,
                                                                 const float* __restrict__ norm,
                                                                 const unsigned long long* __restrict__ rec_tbl,
                                                                 float* __restrict__ gated, float eps) {
    const int h = blockIdx.x, b = blockIdx.y;
    const int kh = h % LB_NK;
    const int j = threadIdx.x;
    __shared__ float sq[LB_S], sk[LB_S];
    __shared__ float sbq[4], sbk[4], sred[4];

    const float* cvb = cv + (size_t)b * LB_CH;
    const float* rb = ba + (size_t)b * LB_BA;
    const float* zb = qkvz + (size_t)b * LB_QKVZ + LB_CH;
    const float scale = 1.0f / sqrtf((float)LB_S);

    // gates (same formulas as linattn_gates)
    const float bt = lb_sigmoid(rb[h]);
    const float dec = expf(lb_softplus(rb[LB_NV + h] + dt_bias[h]) * a[h]);

    // L2 normalisation of q and k (same reduction as linattn_l2)
    const float qv = cvb[kh * LB_S + j];
    const float kv = cvb[LB_KD + kh * LB_S + j];
    float aq = qv * qv, ak = kv * kv;
    for (int o = 16; o > 0; o >>= 1) {
        aq += __shfl_down_sync(0xffffffff, aq, o);
        ak += __shfl_down_sync(0xffffffff, ak, o);
    }
    if ((j & 31) == 0) {
        sbq[j >> 5] = aq;
        sbk[j >> 5] = ak;
    }
    const float vj = cvb[2 * LB_KD + h * LB_S + j];
    __syncthreads();
    const float ssq = sbq[0] + sbq[1] + sbq[2] + sbq[3];
    const float ssk = sbk[0] + sbk[1] + sbk[2] + sbk[3];
    sq[j] = qv / sqrtf(ssq + eps);
    sk[j] = kv / sqrtf(ssk + eps);
    __syncthreads();

    float row[LB_S];
    float* st = (float*)(rec_tbl[b]) + (size_t)h * LB_S * LB_S + j * LB_S;
#pragma unroll
    for (int i = 0; i < LB_S; ++i) row[i] = st[i];
    const float nj = norm[j];

    float sk_acc = 0.0f;
#pragma unroll
    for (int i = 0; i < LB_S; ++i) {
        row[i] *= dec;
        sk_acc += row[i] * sk[i];
    }
    const float r = (vj - sk_acc) * bt;
    float o = 0.0f;
#pragma unroll
    for (int i = 0; i < LB_S; ++i) {
        row[i] += sk[i] * r;
        o += row[i] * sq[i];
    }
    o *= scale;

    // rmsnorm over the 128 outputs of this head, gate with z
    float oo = o * o;
    for (int off = 16; off > 0; off >>= 1) oo += __shfl_down_sync(0xffffffff, oo, off);
    if ((j & 31) == 0) sred[j >> 5] = oo;
    __syncthreads();
    const float tot = sred[0] + sred[1] + sred[2] + sred[3];
    const float rs = 1.0f / sqrtf(tot / (float)LB_S + eps);
    const float zv = zb[h * LB_S + j];
    gated[(size_t)b * LB_VD + h * LB_S + j] = o * rs * nj * lb_sigmoid(zv);

#pragma unroll
    for (int i = 0; i < LB_S; ++i) st[i] = row[i];
}
