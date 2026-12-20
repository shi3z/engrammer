// Kernel family: hc (hyper-connection, 4-stream residual). Entry points are extern "C" __global__ functions.
// Math and layout follow crates/model/src/hyperconnection.rs. Residual layout per token: [hc, n] stream-major.
// Matrix products (down/up projections) are not here: the Rust side calls the shared gemv kernels for them.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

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

// ---------------------------------------------------------------------------------------------------------------------
// Fused kernels (the Rust side picks them for Q8_0 projections; the unfused kernels above stay as the reference path).

// hc_combine followed by hc_rms_norm of the result, one block per (stream s, token t): out = x + block*2*sigmoid(inject)
// (may alias x) and xn = rms_norm(out) * gamma. The arithmetic and the reduction order are those of hc_combine and
// hc_rms_norm, so the outputs equal the unfused pair bit for bit. grid = (hc, T), block = HC_BLOCK.
extern "C" __global__ void hc_combine_norm(const float* x, const float* __restrict__ block_out,
                                           const float* __restrict__ inject, float* out,
                                           const float* __restrict__ gamma, float* __restrict__ xn,
                                           int n, int hc, float eps) {
    __shared__ float red[HC_BLOCK / 32];
    int s = blockIdx.x;
    int t = blockIdx.y;
    long long base = ((long long)t * hc + s) * n;
    float w = 2.0f * hc_sigmoid(inject[t * hc + s]);

    float acc = 0.0f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        float v = x[base + c] + block_out[(long long)t * n + c] * w;
        out[base + c] = v;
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
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        xn[base + c] = out[base + c] * scale * g[c];
    }
}

// Q8_0 helpers, the same as gemv_quant.cu (f16 scale, 32 int8 quants per block).
__device__ __forceinline__ float hc_f16(const uint8_t* p) { return __half2float(*reinterpret_cast<const __half*>(p)); }
__device__ __forceinline__ uint32_t hc_ld16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ float hc_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// Up projection of the hyper-connection mixer with the gated mean fused in:
//   gate[t, r] = dot(W_up[r, :], lo[t, :]) for r = s*n + c, lo = silu(li * inv_hc) (first lr columns of li),
//   mixed[t, c] = (1/hc) sum_s xn[t, s, c] * sigmoid(gate[t, s*n + c]),
//   inject[t, s] = li[t, lr + s] * inv_hc (only when with_inject; written by block 0).
// W_up is Q8_0 [hc*n rows, lr] with lr = 256 and hc = 4 (checked by the Rust side). grid = (n / HC_UP_CB), block = 256.
// Each block owns HC_UP_CB columns (all hc streams, so the gated mean stays in the block) and stages their weight rows
// in shared memory once. Tokens are processed in tiles of HC_UP_TT = 16: lane = (token, half), each lane runs 4 of the
// 8 Q8_0 blocks of the token's dot and the two halves are summed with a shuffle. The lo tile is read conflict-free
// (row pitch HC_UP_PITCH = 260). The summation order differs from gemv_q8_0 (rounding-level differences only).
#define HC_UP_CB 8
#define HC_UP_TT 16
#define HC_UP_LR 256
#define HC_UP_PITCH 260
#define HC_UP_HC 4
#define HC_UP_ROWS (HC_UP_HC * HC_UP_CB)
#define HC_UP_ROWBYTES (HC_UP_LR / 32 * 34)
#define HC_UP_NB (HC_UP_LR / 32)
extern "C" __global__ void hc_up_gate_q8(const float* __restrict__ li, int li_stride, const float* __restrict__ xn,
                                         const uint8_t* __restrict__ wup, float* __restrict__ mixed,
                                         float* __restrict__ inject, int T, int n, int hc, int lr, int with_inject) {
    // lo_raw holds the staged raw weight rows (HC_UP_ROWS * 272 bytes) before the first token tile, then the lo tile.
    __shared__ __align__(16) float lo_raw[HC_UP_TT * HC_UP_PITCH];
    __shared__ __align__(16) int8_t qs[HC_UP_ROWS * HC_UP_LR];
    __shared__ float ws[HC_UP_ROWS * HC_UP_NB];
    __shared__ float gs[HC_UP_TT * HC_UP_ROWS];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int c0 = blockIdx.x * HC_UP_CB;
    const float inv = 1.0f / (float)hc;
    uint8_t* wraw = reinterpret_cast<uint8_t*>(lo_raw);

    // stage the block's weight rows: row q = s * CB + cc is W_up row s * n + c0 + cc (272 bytes, 17 x 16-byte chunks)
    // all loads of a thread are issued before the first store (latency, not bandwidth, bounds this phase)
    constexpr int NSTAGE = (HC_UP_ROWS * (HC_UP_ROWBYTES / 16) + 255) / 256;
    uint4 sv[NSTAGE];
    #pragma unroll
    for (int it = 0; it < NSTAGE; ++it) {
        int idx = tid + it * blockDim.x;
        if (idx < HC_UP_ROWS * (HC_UP_ROWBYTES / 16)) {
            int q = idx / (HC_UP_ROWBYTES / 16), v = idx % (HC_UP_ROWBYTES / 16);
            int s = q / HC_UP_CB, cc = q % HC_UP_CB;
            sv[it] = reinterpret_cast<const uint4*>(wup + (size_t)(s * n + c0 + cc) * HC_UP_ROWBYTES)[v];
        }
    }
    #pragma unroll
    for (int it = 0; it < NSTAGE; ++it) {
        int idx = tid + it * blockDim.x;
        if (idx < HC_UP_ROWS * (HC_UP_ROWBYTES / 16)) reinterpret_cast<uint4*>(wraw)[idx] = sv[it];
    }
    __syncthreads();
    for (int idx = tid; idx < HC_UP_ROWS * HC_UP_LR; idx += blockDim.x) {
        int q = idx / HC_UP_LR, k = idx % HC_UP_LR;
        int b = k / 32, i = k % 32;
        qs[idx] = (int8_t)wraw[q * HC_UP_ROWBYTES + b * 34 + 2 + i];
    }
    for (int idx = tid; idx < HC_UP_ROWS * HC_UP_NB; idx += blockDim.x) {
        int q = idx / HC_UP_NB, b = idx % HC_UP_NB;
        ws[idx] = __half2float(*reinterpret_cast<const __half*>(wraw + q * HC_UP_ROWBYTES + b * 34));
    }
    __syncthreads();

    for (int t0 = 0; t0 < T; t0 += HC_UP_TT) {
        int tt = min(HC_UP_TT, T - t0);
        // lo tile: float4 loads, all issued before the silu / stores (blockDim.x == 256, HC_UP_TT <= 16)
        constexpr int NLO = HC_UP_TT * (HC_UP_LR / 4) / 256;
        float4 lv[NLO];
        #pragma unroll
        for (int it = 0; it < NLO; ++it) {
            int idx = tid + it * blockDim.x;
            if (idx < tt * (HC_UP_LR / 4)) {
                int tl = idx / (HC_UP_LR / 4), k4 = idx % (HC_UP_LR / 4);
                lv[it] = reinterpret_cast<const float4*>(li + (long long)(t0 + tl) * li_stride)[k4];
            }
        }
        #pragma unroll
        for (int it = 0; it < NLO; ++it) {
            int idx = tid + it * blockDim.x;
            if (idx < tt * (HC_UP_LR / 4)) {
                int tl = idx / (HC_UP_LR / 4), k4 = idx % (HC_UP_LR / 4);
                float4 v4 = lv[it];
                float* dst = lo_raw + tl * HC_UP_PITCH + k4 * 4;
                dst[0] = hc_silu(v4.x * inv); dst[1] = hc_silu(v4.y * inv);
                dst[2] = hc_silu(v4.z * inv); dst[3] = hc_silu(v4.w * inv);
            }
        }
        if (with_inject && blockIdx.x == 0) {
            for (int idx = tid; idx < tt * hc; idx += blockDim.x) {
                int tl = idx / hc, s = idx % hc;
                inject[(long long)(t0 + tl) * hc + s] = li[(long long)(t0 + tl) * li_stride + lr + s] * inv;
            }
        }
        __syncthreads();

        // lane = (token tl = lane & 15, half h = lane >> 4): each lane runs 4 of the 8 Q8_0 blocks of its token's dot
        // for the row, and the two halves are summed with a shuffle. Quads of 4 values per step.
        const int tl = lane & 15, h = lane >> 4;
        for (int q = warp; q < HC_UP_ROWS; q += blockDim.x >> 5) {
            const int8_t* qrow = qs + q * HC_UP_LR;
            const float4* xrow = reinterpret_cast<const float4*>(lo_raw + tl * HC_UP_PITCH);
            float acc = 0.0f;
            if (tl < tt) {
                #pragma unroll
                for (int bi = 0; bi < HC_UP_NB / 2; ++bi) {
                    const int b = h * (HC_UP_NB / 2) + bi;
                    float sa = 0.0f, sb = 0.0f;
                    #pragma unroll
                    for (int i4 = 0; i4 < 8; ++i4) {
                        uint32_t qq = *reinterpret_cast<const uint32_t*>(qrow + b * 32 + i4 * 4);
                        float4 xv = xrow[b * 8 + i4];
                        float q0 = (float)(int8_t)(qq & 0xff), q1 = (float)(int8_t)((qq >> 8) & 0xff);
                        float q2 = (float)(int8_t)((qq >> 16) & 0xff), q3 = (float)(int8_t)(qq >> 24);
                        sa = fmaf(q0, xv.x, sa);
                        sa = fmaf(q1, xv.y, sa);
                        sb = fmaf(q2, xv.z, sb);
                        sb = fmaf(q3, xv.w, sb);
                    }
                    acc = fmaf(ws[q * HC_UP_NB + b], sa + sb, acc);
                }
            }
            acc += __shfl_xor_sync(0xffffffffu, acc, 16);
            if (lane < tt) gs[lane * HC_UP_ROWS + q] = acc;
        }
        __syncthreads();

        for (int idx = tid; idx < tt * HC_UP_CB; idx += blockDim.x) {
            int tl = idx / HC_UP_CB, cc = idx % HC_UP_CB;
            int c = c0 + cc;
            long long tok = t0 + tl;
            float acc = 0.0f;
            for (int s = 0; s < hc; ++s) {
                acc += xn[(tok * hc + s) * n + c] * hc_sigmoid(gs[tl * HC_UP_ROWS + s * HC_UP_CB + cc]);
            }
            mixed[tok * n + c] = acc / (float)hc;
        }
        __syncthreads();
    }
}
