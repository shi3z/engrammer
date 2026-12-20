// Kernel family: linattn_b. Batched decode (T = 1) of the linear attention block for B sequences.
// linattn_b_fused (production, one launch) runs conv, gates, L2, the gated delta rule and the gated rmsnorm.
// linattn_b_conv + linattn_b_delta (two launches) are the reference batched core, kept for the tests and the bench.
// Per-sequence arithmetic follows linattn.cu (decode path); the fused kernel differs only in the reduction order of
// the state dot products (see linattn_b_fused).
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

// Fused decode core (T = 1): conv + silu + state shift, gates, L2 of q/k, gated delta rule, gated rmsnorm, in one
// launch. grid (16, B), block 512. Block (kh, b) owns key head kh and the two value heads kh and kh + 16 (both read
// the same q and k), so every conv channel of the step is read and shifted by exactly one block (no inter-block
// ordering needed). Thread t: conv channel of slot t (q 0..127, k 128..255, v of head kh 256..383, v of head kh+16
// 384..511). State of the two heads lives in registers: thread t owns float4 index t + 512k (k = 0..7) of each head,
// i.e. row wid + 16k, columns 4*lane..4*lane+3, so every state load and store is a coalesced 512 B warp access.
// Per-row dot products are reduced with xor-shuffles over the warp. q/k L2 sums use the reduction order of
// linattn_b_delta (same formulas), so the conv output is bitwise that of linattn_b_conv (measured).
extern "C" __global__ void __launch_bounds__(512, 1) linattn_b_fused(const unsigned long long* __restrict__ conv_tbl,
                                                                    const unsigned long long* __restrict__ rec_tbl,
                                                                    const float* __restrict__ qkvz,
                                                                    const float* __restrict__ ba,
                                                                    const float* __restrict__ conv_w,
                                                                    const float* __restrict__ dt_bias,
                                                                    const float* __restrict__ a,
                                                                    const float* __restrict__ norm,
                                                                    float* __restrict__ gated, float eps) {
    const int kh = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const int lane = t & 31, wid = t >> 5;
    __shared__ float s_in[512];
    __shared__ float s_q[128], s_k[128];
    __shared__ float s_bd[2][2];  // [slot][0] beta, [slot][1] decay
    __shared__ float s_ss[16];
    __shared__ float s_o[2][128];
    __shared__ float s_ro[2][16];

    // state of both heads: issued first so that the loads overlap the conv phase
    float4 st[2][8];
    {
        const float4* p0 = reinterpret_cast<const float4*>((float*)(rec_tbl[b]) + (size_t)kh * 16384);
        const float4* p1 = reinterpret_cast<const float4*>((float*)(rec_tbl[b]) + (size_t)(kh + 16) * 16384);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            st[0][k] = p0[t + 512 * k];
            st[1][k] = p1[t + 512 * k];
        }
    }

    // conv + silu + state shift for this thread's channel
    {
        int c;
        if (t < 128) c = kh * LB_S + t;
        else if (t < 256) c = LB_KD + kh * LB_S + (t - 128);
        else if (t < 384) c = LB_KD * 2 + kh * LB_S + (t - 256);
        else c = LB_KD * 2 + (kh + LB_NK) * LB_S + (t - 384);
        float* hist = (float*)(conv_tbl[b]) + (size_t)c * 3;
        const float x0 = hist[0], x1 = hist[1], x2 = hist[2];
        const float x3 = qkvz[(size_t)b * LB_QKVZ + c];
        float s = 0.0f;
        s += conv_w[c * 4 + 0] * x0;
        s += conv_w[c * 4 + 1] * x1;
        s += conv_w[c * 4 + 2] * x2;
        s += conv_w[c * 4 + 3] * x3;
        s_in[t] = s / (1.0f + expf(-s));
        hist[0] = x1;
        hist[1] = x2;
        hist[2] = x3;
    }
    // gates of the two value heads
    if (t < 2) {
        const int hh = kh + LB_NK * t;
        const float* rb = ba + (size_t)b * LB_BA;
        s_bd[t][0] = lb_sigmoid(rb[hh]);
        s_bd[t][1] = expf(lb_softplus(rb[LB_NV + hh] + dt_bias[hh]) * a[hh]);
    }
    __syncthreads();

    // L2 sums: warps 0..3 are q, warps 4..7 are k (same reduction tree as linattn_b_delta)
    {
        float v = s_in[t];
        float ss = v * v;
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffff, ss, o);
        if (lane == 0) s_ss[wid] = ss;
    }
    __syncthreads();
    if (t < 128) {
        const float ssq = s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3];
        s_q[t] = s_in[t] / sqrtf(ssq + eps);
    } else if (t < 256) {
        const float ssk = s_ss[4] + s_ss[5] + s_ss[6] + s_ss[7];
        s_k[t - 128] = s_in[t] / sqrtf(ssk + eps);
    }
    __syncthreads();

    // gated delta rule, both heads; this thread's columns are 4*lane .. 4*lane+3 of rows wid + 16k
    const float scale = 1.0f / sqrtf((float)LB_S);
    float qc[4], kc[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        qc[c] = s_q[lane * 4 + c];
        kc[c] = s_k[lane * 4 + c];
    }
    float o[2][8];
    float ssw[2];
#pragma unroll
    for (int slot = 0; slot < 2; ++slot) {
        const float bt = s_bd[slot][0], dec = s_bd[slot][1];
        float* rec = (float*)(rec_tbl[b]) + (size_t)(kh + LB_NK * slot) * 16384;
        float4* rec4 = reinterpret_cast<float4*>(rec);
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float4& S = st[slot][k];
            S.x *= dec;
            S.y *= dec;
            S.z *= dec;
            S.w *= dec;
            float p = S.x * kc[0] + S.y * kc[1] + S.z * kc[2] + S.w * kc[3];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffff, p, off);
            const int r = wid + 16 * k;
            const float rv = (s_in[2 * LB_S + slot * LB_S + r] - p) * bt;  // v of value head kh + 16 slot
            S.x += kc[0] * rv;
            S.y += kc[1] * rv;
            S.z += kc[2] * rv;
            S.w += kc[3] * rv;
            float po = S.x * qc[0] + S.y * qc[1] + S.z * qc[2] + S.w * qc[3];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) po += __shfl_xor_sync(0xffffffff, po, off);
            o[slot][k] = po * scale;
            ss += o[slot][k] * o[slot][k];
            rec4[t + 512 * k] = S;
        }
        ssw[slot] = ss;
    }
    if (lane == 0) {
#pragma unroll
        for (int slot = 0; slot < 2; ++slot) {
            s_ro[slot][wid] = ssw[slot];
#pragma unroll
            for (int k = 0; k < 8; ++k) s_o[slot][wid + 16 * k] = o[slot][k];
        }
    }
    __syncthreads();

    // gated rmsnorm over the 128 outputs of each value head, gate with z
    if (t < 256) {
        const int slot = t >> 7, r = t & 127, hh = kh + LB_NK * slot;
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) tot += s_ro[slot][w];
        const float rs = 1.0f / sqrtf(tot / (float)LB_S + eps);
        const float zv = qkvz[(size_t)b * LB_QKVZ + LB_CH + hh * LB_S + r];
        gated[(size_t)b * LB_VD + hh * LB_S + r] = s_o[slot][r] * rs * norm[r] * lb_sigmoid(zv);
    }
}
