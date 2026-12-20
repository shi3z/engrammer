// Kernel family: sample. Token selection on the device for B sequences over logits [B, V] f32.
//
//   sample_argmax      one block per row: ids[b] = first index of the maximum (NaN ignored; all NaN -> 0), as
//                      engrammer_tokenizer::sampling::argmax.
//   sample_topk_cand   one block per row: the top-64 candidates in key order (value descending, index ascending).
//                      Each thread keeps its own top-8 in registers; the 256 x 8 candidates are merged in shared
//                      memory. A thread whose 8th candidate beats the merged 64th could hide candidates in the top
//                      64, so its row is flagged.
//   sample_topk_exact  one block per row, only for flagged rows: exact top-64 by 64 selection rounds over the row.
//   sample_draw        one thread per row: temperature softmax over the first k candidates, nucleus (top-p) cut,
//                      draw with the per-sequence RNG (splitmix64 state, advanced on the device) -> ids[b].
//                      temperature <= 0 selects candidate 0 (the argmax).
//   sample_stop        done[b] = 1 when ids[b] is an end-of-generation id (248044, 248046, 248063, 248064, 248065).
#include <stdint.h>
#include <math.h>

#define SK 64          // candidates per row
#define SMT 256        // threads per row block
#define SPT 8          // candidates kept per thread

// key order: a is better than b when its value is larger, or equal with the lower index. Index INT_MAX marks an
// empty candidate (value -inf), which loses every tie.
__device__ __forceinline__ bool s_better(float av, int ai, float bv, int bi) {
    return av > bv || (av == bv && ai < bi);
}

__device__ __forceinline__ unsigned long long s_splitmix_next(unsigned long long* st) {
    unsigned long long s = *st + 0x9E3779B97F4A7C15ull;
    *st = s;
    unsigned long long z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

extern "C" __global__ void sample_argmax(const float* __restrict__ logits, int V, int* __restrict__ ids) {
    __shared__ float bv[SMT];
    __shared__ int bi[SMT];
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)blockIdx.x * V;
    float v0 = -INFINITY;
    int i0 = 0x7fffffff;
    for (int i = tid; i < V; i += SMT) {
        const float v = row[i];
        if (v == v && s_better(v, i, v0, i0)) { v0 = v; i0 = i; }
    }
    bv[tid] = v0;
    bi[tid] = i0;
    __syncthreads();
    for (int s = SMT / 2; s > 0; s >>= 1) {
        if (tid < s && s_better(bv[tid + s], bi[tid + s], bv[tid], bi[tid])) {
            bv[tid] = bv[tid + s];
            bi[tid] = bi[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) ids[blockIdx.x] = bi[0] == 0x7fffffff ? 0 : bi[0];
}

extern "C" __global__ void sample_topk_cand(const float* __restrict__ logits, int V, float* __restrict__ cv,
                                            int* __restrict__ ci, int* __restrict__ flag) {
    __shared__ float pv[SMT * SPT];
    __shared__ int pi[SMT * SPT];
    __shared__ unsigned char alive[SMT * SPT];
    __shared__ float rv[SMT];
    __shared__ int ri[SMT];
    __shared__ int any_flag;
    const int tid = threadIdx.x;
    const int b = blockIdx.x;
    const float* row = logits + (size_t)b * V;

    float tv[SPT];
    int ti[SPT];
    #pragma unroll
    for (int j = 0; j < SPT; ++j) { tv[j] = -INFINITY; ti[j] = 0x7fffffff; }
    for (int i = tid; i < V; i += SMT) {
        const float v = row[i];
        if (v != v) continue;  // NaN: never a candidate
        if (!s_better(v, i, tv[SPT - 1], ti[SPT - 1])) continue;
        int j = SPT - 1;
        while (j > 0 && s_better(v, i, tv[j - 1], ti[j - 1])) {
            tv[j] = tv[j - 1];
            ti[j] = ti[j - 1];
            --j;
        }
        tv[j] = v;
        ti[j] = i;
    }
    #pragma unroll
    for (int j = 0; j < SPT; ++j) {
        pv[tid * SPT + j] = tv[j];
        pi[tid * SPT + j] = ti[j];
        alive[tid * SPT + j] = ti[j] != 0x7fffffff;
    }
    __syncthreads();

    // merge: SK selection rounds over the SMT * SPT pool
    for (int r = 0; r < SK; ++r) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bp = -1;
        for (int q = tid; q < SMT * SPT; q += SMT) {
            if (alive[q] && (bp < 0 || s_better(pv[q], pi[q], bv, bi))) { bv = pv[q]; bi = pi[q]; bp = q; }
        }
        rv[tid] = bp < 0 ? -INFINITY : bv;
        ri[tid] = bp < 0 ? 0x7fffffff : bi;
        // pool position of the local best, kept in a parallel array (reuse alive[] values as the owner test)
        __syncthreads();
        for (int s = SMT / 2; s > 0; s >>= 1) {
            if (tid < s && s_better(rv[tid + s], ri[tid + s], rv[tid], ri[tid])) {
                rv[tid] = rv[tid + s];
                ri[tid] = ri[tid + s];
            }
            __syncthreads();
        }
        const float wv = rv[0];
        const int wi = ri[0];
        if (tid == 0) {
            cv[b * SK + r] = wv;
            ci[b * SK + r] = wi == 0x7fffffff ? 0 : wi;
        }
        // remove the winner from the pool: the thread that holds it clears its slot
        for (int q = tid; q < SMT * SPT; q += SMT) {
            if (alive[q] && pi[q] == wi && pv[q] == wv) alive[q] = 0;
        }
        __syncthreads();
    }

    // flag: a thread whose 8th candidate is strictly better than the merged 64th may have dropped candidates
    if (tid == 0) any_flag = 0;
    __syncthreads();
    const float mv = cv[b * SK + SK - 1];
    const int mi = ci[b * SK + SK - 1];
    if (ti[SPT - 1] != 0x7fffffff && s_better(tv[SPT - 1], ti[SPT - 1], mv, mi)) any_flag = 1;
    __syncthreads();
    if (tid == 0) flag[b] = any_flag;
}

// Exact top-SK for rows with flag[b] != 0: round r picks the best key strictly after the previous pick.
extern "C" __global__ void sample_topk_exact(const float* __restrict__ logits, int V, float* __restrict__ cv,
                                             int* __restrict__ ci, const int* __restrict__ flag) {
    __shared__ float rv[SMT];
    __shared__ int ri[SMT];
    const int tid = threadIdx.x;
    const int b = blockIdx.x;
    if (flag[b] == 0) return;
    const float* row = logits + (size_t)b * V;
    float pvv = INFINITY;
    int pii = -1;
    for (int r = 0; r < SK; ++r) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int i = tid; i < V; i += SMT) {
            const float v = row[i];
            if (v != v) continue;
            // strictly after the previous pick: prev beats (v, i)
            if (!s_better(pvv, pii, v, i)) continue;
            if (s_better(v, i, bv, bi)) { bv = v; bi = i; }
        }
        rv[tid] = bv;
        ri[tid] = bi;
        __syncthreads();
        for (int s = SMT / 2; s > 0; s >>= 1) {
            if (tid < s && s_better(rv[tid + s], ri[tid + s], rv[tid], ri[tid])) {
                rv[tid] = rv[tid + s];
                ri[tid] = ri[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            cv[b * SK + r] = rv[0];
            ci[b * SK + r] = ri[0] == 0x7fffffff ? 0 : ri[0];
        }
        __syncthreads();
        pvv = rv[0];
        pii = ri[0];
    }
}

// One thread per row. k in 1..SK (0 means SK). temp <= 0: greedy. top_p >= 1: no nucleus cut.
extern "C" __global__ void sample_draw(const float* __restrict__ cv, const int* __restrict__ ci, int B, int k, float temp,
                                       float top_p, unsigned long long* __restrict__ rng, int* __restrict__ ids) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float u = (float)(s_splitmix_next(&rng[b]) >> 40) * (1.0f / 16777216.0f);
    if (temp <= 0.f) {
        ids[b] = ci[b * SK];
        return;
    }
    const int kk = (k <= 0 || k > SK) ? SK : k;
    const float* v = cv + b * SK;
    const int* id = ci + b * SK;
    const float mx = v[0];
    float w[SK];
    float total = 0.f;
    for (int i = 0; i < kk; ++i) {
        w[i] = expf((v[i] - mx) / temp);
        total += w[i];
    }
    int n = kk;
    if (top_p < 1.f) {
        const float cut = top_p * total;
        float cum = 0.f;
        for (int i = 0; i < kk; ++i) {
            cum += w[i];
            if (cum >= cut) { n = i + 1; break; }
        }
    }
    float mass = 0.f;
    for (int i = 0; i < n; ++i) mass += w[i];
    const float r = u * mass;
    float acc = 0.f;
    int pick = id[n - 1];
    for (int i = 0; i < n; ++i) {
        acc += w[i];
        if (r < acc) { pick = id[i]; break; }
    }
    ids[b] = pick;
}

extern "C" __global__ void sample_stop(const int* __restrict__ ids, int B, int* __restrict__ done) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int t = ids[b];
    done[b] = (t == 248044 || t == 248046 || t == 248063 || t == 248064 || t == 248065) ? 1 : 0;
}
