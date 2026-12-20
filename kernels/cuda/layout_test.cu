// Layout experiment: the same quantised values (Q8_0, Q4_K, Q5_K, Q6_K) stored in five arrangements.
//   V_A  GGUF block layout as is (rows of nsb super-blocks, each block in GGUF byte order)
//   V_B  SoA: one contiguous array per field over the whole tensor (scales, mins, qs, qh, ...)
//   V_C  SoA with each row's field segment padded to 128 bytes (so each row and each 32-row group starts aligned)
//   V_D  warp-interleaved: for a group of 32 rows, block k of all 32 rows is contiguous (lane = row in group)
//   V_E  mma fragment tiles: 16 rows x 16 K-values; byte/nibble/bit order follows the m16n8k16 A-fragment
//        (lane = 4*(row%8) + col/4, register half = row/8, byte j = col%4). Headers are interleaved in 16-row groups.
// Only the addressing differs between variants. Every variant runs the same kernel template, the same float operations
// in the same order (one thread per row, sequential over K, identical dequantisation expression), so the outputs of
// variants B..E are bitwise equal to variant A. Nothing is re-quantised.
//
// GEMV/GEMM: y[(slice*BT + b) * Rper + local] = sum_k W[r][k] * x[b*K + k], BT = batch (compile-time 1, 8, 64).
// mode 0: plain (rows 0..R, one slice). mode 1: expert grid (blockIdx.y = expert e, rows e*Rper + local, one slice per
// expert). mode 2: split-K (blockIdx.y = split s of gridDim.y, super-blocks [s*nsb/ks, (s+1)*nsb/ks), partial slice s).
#include <stdint.h>
#include <cuda_fp16.h>

enum { KQ8 = 0, KQ4 = 1, KQ5 = 2, KQ6 = 3 };
enum { VA = 0, VB = 1, VC = 2, VD = 3, VE = 4 };

__device__ __forceinline__ float h2f(const uint8_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

// Bytes of one GGUF block (32 values for Q8_0, 256 for the K-quants).
__device__ __forceinline__ int blk_bytes(int K_) {
    return K_ == KQ8 ? 34 : (K_ == KQ4 ? 144 : (K_ == KQ5 ? 176 : 210));
}

// Field record sizes per super-block (SoA variants) and GGUF byte offsets (variant A).
// Field indices: Q8: 0 d, 1 qs. Q4: 0 d, 1 dmin, 2 sc[8], 3 mn[8], 4 qs[128].
// Q5: 0 d, 1 dmin, 2 sc, 3 mn, 4 qh[32], 5 qs[128]. Q6: 0 d, 1 sc[16] (int8), 2 ql[128], 3 qh[64].
__device__ __forceinline__ int fsz(int K_, int f) {
    const int t[4][6] = {{2, 32, 0, 0, 0, 0}, {2, 2, 8, 8, 128, 0}, {2, 2, 8, 8, 32, 128}, {2, 16, 128, 64, 0, 0}};
    return t[K_][f];
}
__device__ __forceinline__ int goff(int K_, int f) {
    const int t[4][6] = {{0, 2, 0, 0, 0, 0}, {0, 2, 4, 4, 16, 0}, {0, 2, 4, 4, 16, 48}, {208, 192, 0, 128, 0, 0}};
    return t[K_][f];
}
__device__ __forceinline__ int qs_idx(int K_) { return K_ == KQ8 ? 1 : (K_ == KQ4 ? 4 : (K_ == KQ5 ? 5 : 2)); }
__device__ __forceinline__ int qh_idx(int K_) { return K_ == KQ5 ? 4 : 3; }  // Q5 qh, Q6 qh

// Address of record field f of super-block sb in row r (for header/side fields and the byte-wise qs fields).
template <int K_, int V_>
__device__ __forceinline__ uint8_t* fld(uint8_t* const* p, int nsb, int r, int sb, int f) {
    if (V_ == VA) return p[0] + ((size_t)r * nsb + sb) * blk_bytes(K_) + goff(K_, f);
    const int s = fsz(K_, f);
    if (V_ == VB) return p[f] + ((size_t)r * nsb + sb) * s;
    if (V_ == VC) {
        const size_t rs = ((size_t)nsb * s + 127) / 128 * 128;
        return p[f] + (size_t)r * rs + (size_t)sb * s;
    }
    if (V_ == VD) return p[f] + ((size_t)((r >> 5) * nsb + sb) * 32 + (r & 31)) * s;
    return p[f] + ((size_t)((r >> 4) * nsb + sb) * 16 + (r & 15)) * s;  // VE headers
}

// Byte address and bit shift of the quantised value bits of (r, sb, e). Plane 0: low bits (8 for Q8, 4 for K-quants),
// plane 1: high bits (1 for Q5, 2 for Q6). e = value index inside the super-block (0..31 for Q8, 0..255 otherwise).
template <int K_, int V_>
__device__ __forceinline__ void planes(uint8_t* const* p, int nsb, int r, int sb, int e,
                                       uint8_t*& a0, int& s0, uint8_t*& a1, int& s1) {
    const int rg = r >> 4, rr = r & 15;
    if (K_ == KQ8) {
        if (V_ == VE) {
            const int c = e & 15, lane = ((rr & 7) << 2) | (c >> 2), h = rr >> 3, j = c & 3;
            const size_t tile = (size_t)rg * (nsb * 2) + sb * 2 + (e >> 4);
            a0 = p[1] + tile * 256 + lane * 8 + h * 4 + j;
        } else {
            a0 = fld<K_, V_>(p, nsb, r, sb, 1) + e;
        }
        s0 = 0;
        a1 = nullptr;
        s1 = 0;
        return;
    }
    if (K_ == KQ4 || K_ == KQ5) {
        const int qs = qs_idx(K_), qh = qh_idx(K_);
        if (V_ == VE) {
            const int c = e & 15, lane = ((rr & 7) << 2) | (c >> 2), h = rr >> 3, j = c & 3, n = h * 4 + j;
            const size_t tile = (size_t)rg * (nsb * 16) + sb * 16 + (e >> 4);
            a0 = p[qs] + tile * 128 + lane * 4 + (n >> 1);
            s0 = (n & 1) * 4;
            if (K_ == KQ5) {
                a1 = p[qh] + tile * 32 + lane;
                s1 = n;
            }
        } else {
            a0 = fld<K_, V_>(p, nsb, r, sb, qs) + (e >> 6) * 32 + (e & 31);
            s0 = ((e >> 5) & 1) * 4;
            if (K_ == KQ5) {
                a1 = fld<K_, V_>(p, nsb, r, sb, qh) + (e & 31);
                s1 = e >> 5;
            }
        }
        return;
    }
    // Q6_K
    if (V_ == VE) {
        const int c = e & 15, lane = ((rr & 7) << 2) | (c >> 2), h = rr >> 3, j = c & 3, n = h * 4 + j;
        const size_t tile = (size_t)rg * (nsb * 16) + sb * 16 + (e >> 4);
        a0 = p[2] + tile * 128 + lane * 4 + (n >> 1);
        s0 = (n & 1) * 4;
        a1 = p[3] + tile * 64 + lane * 2 + ((2 * n) >> 3);
        s1 = (2 * n) & 7;
    } else {
        const int half = e >> 7, l = e & 127, qq = l >> 5, i = l & 31;
        a0 = fld<K_, V_>(p, nsb, r, sb, 2) + half * 64 + (qq & 1) * 32 + i;
        s0 = (qq >> 1) * 4;
        a1 = fld<K_, V_>(p, nsb, r, sb, 3) + half * 32 + i;
        s1 = 2 * qq;
    }
}

// Signed quantised value of (r, sb, e): int8 for Q8_0, 0..31 for Q5_K, 0..15 for Q4_K, -32..31 for Q6_K.
template <int K_, int V_>
__device__ __forceinline__ int qval(uint8_t* const* p, int nsb, int r, int sb, int e) {
    uint8_t *a0, *a1;
    int s0, s1;
    planes<K_, V_>(p, nsb, r, sb, e, a0, s0, a1, s1);
    if (K_ == KQ8) return (int)(int8_t)*a0;
    const int lo = (*a0 >> s0) & 0xF;
    if (K_ == KQ4) return lo;
    if (K_ == KQ5) return lo | (((*a1 >> s1) & 1) << 4);
    return (lo | (((*a1 >> s1) & 3) << 4)) - 32;
}

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Scale s and offset m of group g (Q8: the block; Q4/Q5: 32 values; Q6: 16 values). w = s * q - m.
template <int K_, int V_>
__device__ __forceinline__ void group(uint8_t* const* p, int nsb, int r, int sb, int g, float& s, float& m) {
    if (K_ == KQ8) {
        s = h2f(fld<K_, V_>(p, nsb, r, sb, 0));
        m = 0.f;
        return;
    }
    if (K_ == KQ6) {
        const float d = h2f(fld<K_, V_>(p, nsb, r, sb, 0));
        const int scv = (int)(int8_t)fld<K_, V_>(p, nsb, r, sb, 1)[g];
        s = __fmul_rn(d, (float)scv);
        m = 0.f;
        return;
    }
    const float d = h2f(fld<K_, V_>(p, nsb, r, sb, 0));
    const float dmin = h2f(fld<K_, V_>(p, nsb, r, sb, 1));
    int sc, mn;
    if (V_ == VA) {
        scale_min_k4(g, fld<K_, V_>(p, nsb, r, sb, 2), sc, mn);
    } else {
        sc = fld<K_, V_>(p, nsb, r, sb, 2)[g];
        mn = fld<K_, V_>(p, nsb, r, sb, 3)[g];
    }
    s = __fmul_rn(d, (float)sc);
    m = __fmul_rn(dmin, (float)mn);
}

// ---------------------------------------------------------------- GEMV / GEMM body (one thread per row)
template <int K_, int V_, int BT>
__device__ __forceinline__ void gemv_body(uint8_t* const* p, int R, int Rper, int K, int mode, const float* x, float* y) {
    constexpr int NV = (K_ == KQ8) ? 32 : 256;
    constexpr int GS = (K_ == KQ8) ? 32 : ((K_ == KQ6) ? 16 : 32);
    constexpr int NG = NV / GS;
    (void)R;
    const int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= Rper) return;
    const int gy = blockIdx.y;
    const int r = (mode == 1) ? gy * Rper + local : local;
    const int nsb = K / NV;
    int sb0 = 0, sb1 = nsb;
    if (mode == 2) {
        sb0 = gy * nsb / gridDim.y;
        sb1 = (gy + 1) * nsb / gridDim.y;
    }
    const int slice = (mode == 0) ? 0 : gy;
    float acc[BT];
#pragma unroll
    for (int b = 0; b < BT; ++b) acc[b] = 0.f;
    for (int sb = sb0; sb < sb1; ++sb) {
#pragma unroll 1
        for (int g = 0; g < NG; ++g) {
            float s, m;
            group<K_, V_>(p, nsb, r, sb, g, s, m);
#pragma unroll 2
            for (int i = 0; i < GS; ++i) {
                const int e = g * GS + i;
                const int q = qval<K_, V_>(p, nsb, r, sb, e);
                const float w = __fsub_rn(__fmul_rn(s, (float)q), m);
                const int xi = sb * NV + e;
#pragma unroll
                for (int b = 0; b < BT; ++b) acc[b] = __fadd_rn(acc[b], __fmul_rn(w, x[b * K + xi]));
            }
        }
    }
#pragma unroll
    for (int b = 0; b < BT; ++b) y[((size_t)slice * BT + b) * Rper + local] = acc[b];
}

// ---------------------------------------------------------------- conversion GGUF (variant A) -> variant V_
// Thread per (row, super-block). Destination must be zeroed; stores are 32-bit atomicOr on the containing word.
__device__ __forceinline__ void st_bits(uint8_t* a, int s, int nb, unsigned v) {
    const unsigned long long ua = (unsigned long long)a;
    unsigned* w = (unsigned*)(ua & ~3ull);
    const unsigned sh = (unsigned)((ua & 3ull) * 8 + s);
    const unsigned mask = (nb >= 32) ? ~0u : ((1u << nb) - 1u);
    atomicOr(w, (v & mask) << sh);
}

template <int K_, int V_>
__device__ __forceinline__ void conv_body(uint8_t* const* src, uint8_t* const* dst, int R, int K) {
    constexpr int NV = (K_ == KQ8) ? 32 : 256;
    const int nsb = K / NV;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)R * nsb) return;
    const int r = (int)(idx / nsb), sb = (int)(idx % nsb);
    // headers
    if (K_ == KQ8) {
        const uint8_t* s0 = fld<K_, VA>(src, nsb, r, sb, 0);
        uint8_t* d0 = fld<K_, V_>(dst, nsb, r, sb, 0);
        st_bits(d0, 0, 8, s0[0]);
        st_bits(d0 + 1, 0, 8, s0[1]);
    } else if (K_ == KQ6) {
        const uint8_t* s0 = fld<K_, VA>(src, nsb, r, sb, 0);
        uint8_t* d0 = fld<K_, V_>(dst, nsb, r, sb, 0);
        st_bits(d0, 0, 8, s0[0]);
        st_bits(d0 + 1, 0, 8, s0[1]);
        const uint8_t* ss = fld<K_, VA>(src, nsb, r, sb, 1);
        uint8_t* ds = fld<K_, V_>(dst, nsb, r, sb, 1);
        for (int g = 0; g < 16; ++g) st_bits(ds + g, 0, 8, ss[g]);
    } else {
        const uint8_t* s0 = fld<K_, VA>(src, nsb, r, sb, 0);
        const uint8_t* s1 = fld<K_, VA>(src, nsb, r, sb, 1);
        uint8_t* d0 = fld<K_, V_>(dst, nsb, r, sb, 0);
        uint8_t* d1 = fld<K_, V_>(dst, nsb, r, sb, 1);
        st_bits(d0, 0, 8, s0[0]);
        st_bits(d0 + 1, 0, 8, s0[1]);
        st_bits(d1, 0, 8, s1[0]);
        st_bits(d1 + 1, 0, 8, s1[1]);
        const uint8_t* packed = fld<K_, VA>(src, nsb, r, sb, 2);
        uint8_t* dsc = fld<K_, V_>(dst, nsb, r, sb, 2);
        uint8_t* dmn = fld<K_, V_>(dst, nsb, r, sb, 3);
        for (int g = 0; g < 8; ++g) {
            int sc, mn;
            scale_min_k4(g, packed, sc, mn);
            st_bits(dsc + g, 0, 8, (unsigned)sc);
            st_bits(dmn + g, 0, 8, (unsigned)mn);
        }
    }
    // values
    for (int e = 0; e < NV; ++e) {
        const int q = qval<K_, VA>(src, nsb, r, sb, e);
        uint8_t *a0, *a1;
        int s0, s1;
        planes<K_, V_>(dst, nsb, r, sb, e, a0, s0, a1, s1);
        if (K_ == KQ8) {
            st_bits(a0, 0, 8, (unsigned)(uint8_t)(int8_t)q);
        } else if (K_ == KQ4) {
            st_bits(a0, s0, 4, (unsigned)q);
        } else if (K_ == KQ5) {
            st_bits(a0, s0, 4, (unsigned)(q & 15));
            st_bits(a1, s1, 1, (unsigned)((q >> 4) & 1));
        } else {
            const unsigned raw = (unsigned)(q + 32);
            st_bits(a0, s0, 4, raw & 15u);
            st_bits(a1, s1, 2, (raw >> 4) & 3u);
        }
    }
}

// Split-K / expert-grid reduction: y[i] = sum over slices s = 0..ks-1 of part[s * n + i], in increasing s.
extern "C" __global__ void lt_reduce(const float* __restrict__ part, float* __restrict__ y, int ks, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.f;
    for (int s = 0; s < ks; ++s) acc = __fadd_rn(acc, part[(size_t)s * n + i]);
    y[i] = acc;
}

// ---------------------------------------------------------------- instantiations
#define LT_GEMV(NAME, KC, VC, BT)                                                                              \
    extern "C" __global__ void lt_gemv_##NAME(uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3, uint8_t* p4,  \
                                              uint8_t* p5, int R, int Rper, int K, int mode,                     \
                                              const float* x, float* y) {                                        \
        uint8_t* p[6] = {p0, p1, p2, p3, p4, p5};                                                                \
        gemv_body<KC, VC, BT>(p, R, Rper, K, mode, x, y);                                                        \
    }

#define LT_CONV(NAME, KC, VC)                                                                                   \
    extern "C" __global__ void lt_conv_##NAME(uint8_t* src, uint8_t* d0, uint8_t* d1, uint8_t* d2, uint8_t* d3, \
                                              uint8_t* d4, uint8_t* d5, int R, int K) {                          \
        uint8_t* s[6] = {src, src, src, src, src, src};                                                         \
        uint8_t* d[6] = {d0, d1, d2, d3, d4, d5};                                                                \
        conv_body<KC, VC>(s, d, R, K);                                                                          \
    }

#define LT_KIND(KN, KC)                                                                                          \
    LT_GEMV(KN##_a_b1, KC, VA, 1)   LT_GEMV(KN##_a_b8, KC, VA, 8)   LT_GEMV(KN##_a_b64, KC, VA, 64)              \
    LT_GEMV(KN##_b_b1, KC, VB, 1)   LT_GEMV(KN##_b_b8, KC, VB, 8)   LT_GEMV(KN##_b_b64, KC, VB, 64)              \
    LT_GEMV(KN##_c_b1, KC, VC, 1)   LT_GEMV(KN##_c_b8, KC, VC, 8)   LT_GEMV(KN##_c_b64, KC, VC, 64)              \
    LT_GEMV(KN##_d_b1, KC, VD, 1)   LT_GEMV(KN##_d_b8, KC, VD, 8)   LT_GEMV(KN##_d_b64, KC, VD, 64)              \
    LT_GEMV(KN##_e_b1, KC, VE, 1)   LT_GEMV(KN##_e_b8, KC, VE, 8)   LT_GEMV(KN##_e_b64, KC, VE, 64)              \
    LT_CONV(KN##_b, KC, VB)  LT_CONV(KN##_c, KC, VC)  LT_CONV(KN##_d, KC, VD)  LT_CONV(KN##_e, KC, VE)

LT_KIND(q8, KQ8)
LT_KIND(q4k, KQ4)
LT_KIND(q5k, KQ5)
LT_KIND(q6k, KQ6)
