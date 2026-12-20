// Grouped (per-expert) quantized GEMM for the routed MoE block of Qwen4-35B-A3B.
//
// Included by moe.cu, so the kernels are loaded with the "moe" module (kernels are registered per module in
// backend-cuda KERNEL_IMAGES; moe.cubin is registered). Also builds on its own as gemm.cubin. Self-contained:
// helpers are prefixed gg_.
//
// Pipeline (all on one stream, no host readback):
//   moe_gq_build   ids [np] -> counts [256], offs [257], list [np] (pair indices grouped by expert)
//   moe_gq_quant   f32 rows -> f16 rows with one f32 scale per row (max |x| mapped to 1)
//   moe_gq_gateup  for expert e and 64 rows of gate and up: acc = W * X_e on tensor cores, then
//                  hid[p, r] = silu(gate) * up for every pair p of the expert
//   moe_gq_quant   hid -> f16 hq with per-pair scale
//   moe_gq_down    for expert e and 64 rows of down: down[p, r] = W_down * hq[p]
//
// Each block owns one expert (blockIdx.y) and 64 output rows (blockIdx.x). Its pair list is walked in passes of 32
// pairs and K in chunks of 64. Per chunk the weight rows are dequantised once into shared memory as f16 and
// multiplied with the f16 activations of all pairs in the pass by mma.sync m16n8k16 (f32 accumulators). Weight bytes
// are therefore read once per block for all tokens routed to the expert (for T <= 32 a single pass covers them all).
//
// Precision: activations are f16 with one f32 scale per row (relative rounding 2^-11 per element); weights are f16
// after dequantisation (the Q4K/Q5K/Q6K values d*sc*q - dmin*m are exact in f32 and rounded once to f16). Products
// and sums are f32.
#include <stdint.h>
#include <cuda_fp16.h>

#define GG_ROWS 32      // output rows per block (2 warps x m16)
#define GG_K 64         // K values per smem chunk
#define GG_PAIRS 32     // pairs per pass (4 n8 mma tiles)
#define GG_LD 72        // smem row stride in halves (64 + 8 pad: 144 bytes, ldmatrix-aligned)
#define GG_THREADS 64   // = 32 * GG_ROWS / 16
#define GG_RAWB 224     // smem row stride of one staged superblock (>= 210 bytes of Q6_K, multiple of 16)
#define GG_QTHREADS 128 // threads of moe_gq_quant (one row per block)
#define GG_TOPK 8
#define GG_MAX_PAIRS 512

__device__ __forceinline__ int gg_blkbytes(int kind) { return kind == 0 ? 144 : (kind == 1 ? 176 : 210); }

__device__ __forceinline__ void gg_scale_min(int j, const uint8_t* q, float* sc, float* m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Dequantises 8 consecutive values v0..v0+7 (v0 % 8 == 0) of one 256-value superblock `blk` (GGUF block layout).
// kind: 0 = Q4_K, 1 = Q5_K, 2 = Q6_K. The 8 values share one scale (a 32-value group, or a 16-value half for Q6_K).
__device__ __forceinline__ void gg_dequant8f(int kind, const uint8_t* blk, int v0, float* v) {
    if (kind < 2) {
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        const float dmin = __half2float(*reinterpret_cast<const __half*>(blk + 2));
        const int g = v0 >> 5, l0 = v0 & 31, sh = (g & 1) * 4;
        float sc, m;
        gg_scale_min(g, blk + 4, &sc, &m);
        const float a = d * sc, b = dmin * m;
        const uint8_t* qs = blk + (kind == 0 ? 16 : 48) + 32 * (g >> 1) + l0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int nib = (qs[i] >> sh) & 15;
            if (kind == 1) nib |= ((blk[16 + l0 + i] >> g) & 1) << 4;
            v[i] = a * (float)nib - b;
        }
    } else {
        const float d = __half2float(*reinterpret_cast<const __half*>(blk + 208));
        const int h = v0 >> 7, r = v0 & 127, qq = r >> 5, l0 = r & 31;
        const float sc = d * (float)(int8_t)blk[192 + h * 8 + 2 * qq + (l0 >> 4)];
        const uint8_t* ql = blk + h * 64 + (qq & 1) * 32 + l0;
        const uint8_t* qh = blk + 128 + h * 32 + l0;
        const int sh = (qq >> 1) * 4, hs = 2 * qq;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q = (((ql[i] >> sh) & 15) | (((qh[i] >> hs) & 3) << 4)) - 32;
            v[i] = sc * (float)q;
        }
    }
}

// f16-rounded variant of gg_dequant8f (the values rounded to f16 in pairs).
__device__ __forceinline__ void gg_dequant8(int kind, const uint8_t* blk, int v0, __half2* out) {
    float v[8];
    gg_dequant8f(kind, blk, v0, v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
}

__device__ __forceinline__ void gg_mma(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void gg_ldsm_x4(uint32_t* r, const __half* p) {
    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void gg_ldsm_x2(uint32_t* r, const __half* p) {
    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

// NMAT = 2: gate (W0) and up (W1) with the SwiGLU epilogue; NMAT = 1: one matrix (W0), raw output.
// IN_DIV: the input row of pair p is p / IN_DIV (gate/up: token of the pair; down: the pair's own hidden row).
// X: f16 [rows of inputs, K] with f32 scale Xsc[input row]. Output: out[p, r] f32 for r in 0..rows.
template <int NMAT, int IN_DIV>
__device__ __forceinline__ void gg_body(const uint8_t* W0, int kind0, unsigned long long eb0,
                                        const uint8_t* W1, int kind1, unsigned long long eb1,
                                        const __half* __restrict__ X, const float* __restrict__ Xsc,
                                        const int* __restrict__ counts, const int* __restrict__ offs,
                                        const int* __restrict__ list, int rows, int K, float* out) {
    __shared__ __align__(16) uint8_t raw[NMAT][GG_ROWS][GG_RAWB];   // superblock bytes of the rows, staged per 256 K
    __shared__ __align__(16) __half As[NMAT][GG_ROWS][GG_LD];       // dequantised f16 weights of the current 64 K
    __shared__ __align__(16) __half Xs[GG_PAIRS][GG_LD];            // f16 activations of the pass's pairs

    const int e = blockIdx.y;
    const int ne = counts[e];
    if (ne == 0) return;
    const int off = offs[e];
    const int row0 = blockIdx.x * GG_ROWS;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tq = lane & 3;
    const int nb = K / 256;
    const int bb0 = gg_blkbytes(kind0), bb1 = NMAT > 1 ? gg_blkbytes(kind1) : bb0;
    const uint8_t* A0 = W0 + (size_t)e * eb0 + (size_t)row0 * nb * bb0;
    const uint8_t* A1 = NMAT > 1 ? W1 + (size_t)e * eb1 + (size_t)row0 * nb * bb1 : A0;
    const bool vec16 = (bb0 % 16 == 0) && (bb1 % 16 == 0);  // Q4_K / Q5_K rows: 16-byte aligned superblocks

    for (int pass = 0; pass * GG_PAIRS < ne; ++pass) {
        const int np_here = min(GG_PAIRS, ne - pass * GG_PAIRS);
        float acc[NMAT][4][4];
        #pragma unroll
        for (int m = 0; m < NMAT; ++m)
            #pragma unroll
            for (int nc = 0; nc < 4; ++nc)
                #pragma unroll
                for (int c = 0; c < 4; ++c) acc[m][nc][c] = 0.f;

        for (int kc = 0; kc < K; kc += GG_K) {
            // activations of the pairs of this pass (zero beyond np_here)
            for (int i = tid; i < GG_PAIRS * 8; i += GG_THREADS) {
                const int j = i >> 3, c8 = i & 7;
                uint4 val = make_uint4(0, 0, 0, 0);
                if (j < np_here) {
                    const int p = list[off + pass * GG_PAIRS + j];
                    val = *reinterpret_cast<const uint4*>(X + (size_t)(p / IN_DIV) * K + kc + c8 * 8);
                }
                *reinterpret_cast<uint4*>(&Xs[j][c8 * 8]) = val;
            }
            const int sb = kc >> 8, vb = kc & 255;
            if (vb == 0) {
                // stage the superblock bytes of every row (coalesced; bytes past the block size are not read)
                if (vec16) {
                    for (int i = tid; i < NMAT * GG_ROWS * 11; i += GG_THREADS) {
                        const int m = i / (GG_ROWS * 11), rem = i - m * GG_ROWS * 11;
                        const int r = rem / 11, w = rem - r * 11;
                        const int bb = m == 0 ? bb0 : bb1;
                        if (w * 16 < bb) {
                            const uint8_t* src = (m == 0 ? A0 : A1) + (size_t)r * nb * bb + sb * bb + w * 16;
                            *reinterpret_cast<uint4*>(&raw[m][r][w * 16]) = *reinterpret_cast<const uint4*>(src);
                        }
                    }
                } else {
                    for (int i = tid; i < NMAT * GG_ROWS * 105; i += GG_THREADS) {
                        const int m = i / (GG_ROWS * 105), rem = i - m * GG_ROWS * 105;
                        const int r = rem / 105, w = rem - r * 105;
                        const int bb = m == 0 ? bb0 : bb1;
                        if (2 * w < bb) {
                            const uint8_t* src = (m == 0 ? A0 : A1) + (size_t)r * nb * bb + sb * bb + 2 * w;
                            *reinterpret_cast<uint16_t*>(&raw[m][r][2 * w]) = *reinterpret_cast<const uint16_t*>(src);
                        }
                    }
                }
            }
            __syncthreads();  // Xs and raw ready
            // dequantise this 64-value chunk from the staged superblock into f16 tiles
            for (int i = tid; i < NMAT * GG_ROWS * 8; i += GG_THREADS) {
                const int m = i / (GG_ROWS * 8);
                const int rem = i - m * GG_ROWS * 8;
                const int r = rem >> 3, it = rem & 7;
                gg_dequant8(m == 0 ? kind0 : kind1, raw[m][r], vb + it * 8, reinterpret_cast<__half2*>(&As[m][r][it * 8]));
            }
            __syncthreads();  // As ready

            #pragma unroll
            for (int ks = 0; ks < GG_K / 16; ++ks) {
                uint32_t a[NMAT][4];
                #pragma unroll
                for (int m = 0; m < NMAT; ++m)
                    gg_ldsm_x4(a[m], &As[m][warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][ks * 16 + ((lane >> 4) & 1) * 8]);
                #pragma unroll
                for (int nc = 0; nc < 4; ++nc) {
                    uint32_t b[2];
                    gg_ldsm_x2(b, &Xs[nc * 8 + (lane & 7)][ks * 16 + ((lane >> 3) & 1) * 8]);
                    #pragma unroll
                    for (int m = 0; m < NMAT; ++m) gg_mma(acc[m][nc], a[m], b);
                }
            }
            __syncthreads();  // mma done with As / Xs
        }

        // epilogue: C fragment c0,c1 = (row g, pairs 2tq, 2tq+1); c2,c3 = (row g+8, same pairs)
        #pragma unroll
        for (int nc = 0; nc < 4; ++nc) {
            #pragma unroll
            for (int cn = 0; cn < 2; ++cn) {
                const int j = nc * 8 + 2 * tq + cn;
                if (j >= np_here) continue;
                const int p = list[off + pass * GG_PAIRS + j];
                const float s = Xsc[p / IN_DIV];
                #pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    const int r = row0 + warp * 16 + g + ri * 8;
                    const float v0 = acc[0][nc][ri * 2 + cn] * s;
                    float res = v0;
                    if (NMAT == 2) {
                        const float u = acc[1][nc][ri * 2 + cn] * s;
                        res = v0 / (1.0f + expf(-v0)) * u;
                    }
                    out[(size_t)p * rows + r] = res;
                }
            }
        }
    }
}

// Expert-group offsets and pair lists from the top-8 ids (one block, 256 threads). counts[e], offs[e] (exclusive
// prefix), offs[256] = np, list[offs[e] .. offs[e] + counts[e]) = pair indices p with ids[p] == e (order unspecified).
extern "C" __global__ void moe_gq_build(const int* __restrict__ ids, int np, int* __restrict__ counts,
                                        int* __restrict__ offs, int* __restrict__ list) {
    __shared__ int cnt[256];
    __shared__ int scan[256];
    __shared__ int pos[GG_MAX_PAIRS];
    const int tid = threadIdx.x;
    cnt[tid] = 0;
    __syncthreads();
    for (int p = tid; p < np; p += 256) pos[p] = atomicAdd(&cnt[ids[p]], 1);
    __syncthreads();
    const int v = cnt[tid];
    scan[tid] = v;
    __syncthreads();
    for (int s = 1; s < 256; s <<= 1) {
        const int t = tid >= s ? scan[tid - s] : 0;
        __syncthreads();
        scan[tid] += t;
        __syncthreads();
    }
    const int excl = scan[tid] - v;
    counts[tid] = v;
    offs[tid] = excl;
    if (tid == 0) offs[256] = np;
    __syncthreads();
    for (int p = tid; p < np; p += 256) {
        const int e = ids[p];
        list[offs[e] + pos[p]] = p;
    }
}

// Per-row f16 quantisation: dst[r, :] = src[r, :] / scl[r], scl[r] = max |src[r, :]| (1 if the row is zero).
// Block = 128 threads (GG_QTHREADS), one row per block. K values per row.
extern "C" __global__ void moe_gq_quant(const float* __restrict__ src, __half* __restrict__ dst, float* __restrict__ scl,
                                        int K) {
    __shared__ float red[GG_QTHREADS];
    const int tid = threadIdx.x;
    const float* s = src + (size_t)blockIdx.x * K;
    __half* d = dst + (size_t)blockIdx.x * K;
    float mx = 0.f;
    for (int i = tid; i < K; i += GG_QTHREADS) mx = fmaxf(mx, fabsf(s[i]));
    red[tid] = mx;
    __syncthreads();
    for (int st = GG_QTHREADS / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] = fmaxf(red[tid], red[tid + st]);
        __syncthreads();
    }
    const float m = red[0] > 0.f ? red[0] : 1.f;
    if (tid == 0) scl[blockIdx.x] = m;
    const float inv = 1.f / m;
    for (int i = tid; i < K; i += GG_QTHREADS) d[i] = __float2half(s[i] * inv);
}

// hid[p, r] = silu(sum_k Wg[e][r,k] x_k) * (sum_k Wu[e][r,k] x_k), x = the token row of pair p (p / 8).
// Grid (rows / 32, 256 experts), block 64. rows = n_ff, K = n_embd.
extern "C" __global__ void moe_gq_gateup(const uint8_t* __restrict__ Wg, int kg, unsigned long long ebg,
                                         const uint8_t* __restrict__ Wu, int ku, unsigned long long ebu,
                                         const __half* __restrict__ xh, const float* __restrict__ xs,
                                         const int* __restrict__ counts, const int* __restrict__ offs,
                                         const int* __restrict__ list, int rows, int K, float* __restrict__ hid) {
    gg_body<2, GG_TOPK>(Wg, kg, ebg, Wu, ku, ebu, xh, xs, counts, offs, list, rows, K, hid);
}

// down[p, r] = sum_k Wd[e][r,k] hq[p, k] * hs[p]. Grid (rows / 32, 256 experts), block 64. rows = n_embd, K = n_ff.
extern "C" __global__ void moe_gq_down(const uint8_t* __restrict__ W, int kd, unsigned long long eb,
                                       const __half* __restrict__ hq, const float* __restrict__ hs,
                                       const int* __restrict__ counts, const int* __restrict__ offs,
                                       const int* __restrict__ list, int rows, int K, float* __restrict__ down) {
    gg_body<1, 1>(W, kd, eb, W, kd, eb, hq, hs, counts, offs, list, rows, K, down);
}
