// Kernel family: cache. Device-side LRU expert cache for host-mapped (zero-copy) MoE experts.
// Entry points are extern "C" __global__ functions. All decisions are made on the device; the host never reads
// the table in the hot path.
//
// Per-layer parameter block `prm` (device memory, uploaded once at construction), 9 x u64:
//   [0..3)  host-mapped device address of gate / up / down expert tensor (expert e starts at base + e * bytes[p])
//   [3..6)  device address of the slot pool of gate / up / down
//   [6..9)  bytes of one expert for gate / up / down (multiple of 16)
// Pool layout: slot s of projection p starts at slot_base[p] + s * bytes[p].
//
// Pinned slots: slots [0, n_pin) of a layer hold pinned experts and are never victims; the LRU region is
// [n_pin, n_slots). Output of cache_lookup: out[pair * 3 + p] = device address the MoE kernel must read for that (pair, projection):
// the slot when resident (hit or just-assigned miss), or the zero-copy host-mapped address when no slot is available.
#include <stdint.h>

#define LOOKUP_THREADS 256
#define FILL_THREADS 256
#define FILL_CHUNK 16  // bytes per thread per iteration (uint4)

// One block. protect != 0: first touch (stamp = cur) every slot whose expert is resident at the start of the call. Then, for
// each pair in order: hit -> refresh LRU stamp; miss -> evict the least recently used slot that was not
// touched in this call, assign it, and append (expert, slot) to the miss list. counters[0] += hits, counters[1] += misses.
extern "C" __global__ void cache_lookup(const int* __restrict__ ids, int n_pairs, const unsigned long long* __restrict__ prm,
                                        int* __restrict__ table, int* __restrict__ owner, unsigned* __restrict__ stamp,
                                        int n_slots, int lo, unsigned cur, unsigned long long* __restrict__ out,
                                        int* __restrict__ miss, int* __restrict__ miss_count,
                                        unsigned long long* __restrict__ counters, int protect)
{
    __shared__ unsigned long long best_key[LOOKUP_THREADS];
    __shared__ int e_sh, slot_sh, mc_sh;
    const int t = threadIdx.x;
    if (t == 0) mc_sh = 0;
    __syncthreads();
    if (protect) {
        // every expert resident at the start of the call is touched before the first miss: no miss can take its slot
        for (int p = t; p < n_pairs; p += LOOKUP_THREADS) {
            const int s = table[ids[p]];
            if (s >= 0) stamp[s] = cur;
        }
        __syncthreads();
    }

    for (int p = 0; p < n_pairs; ++p) {
        if (t == 0) {
            e_sh = ids[p];
            slot_sh = table[e_sh];
        }
        __syncthreads();
        const int e = e_sh;
        if (slot_sh >= 0) {
            if (t == 0) {
                stamp[slot_sh] = cur;
                for (int q = 0; q < 3; ++q)
                    out[p * 3 + q] = prm[3 + q] + (unsigned long long)slot_sh * prm[6 + q];
                counters[0] += 1;
            }
            __syncthreads();
            continue;
        }
        // miss: argmin over (stamp, slot) among slots not used in this call (stamp != cur)
        unsigned long long k = ~0ull;
        for (int s = lo + t; s < n_slots; s += LOOKUP_THREADS) {
            unsigned st = stamp[s];
            if (st != cur) {
                unsigned long long kk = ((unsigned long long)st << 32) | (unsigned)s;
                if (kk < k) k = kk;
            }
        }
        best_key[t] = k;
        __syncthreads();
        for (int off = LOOKUP_THREADS / 2; off > 0; off >>= 1) {
            if (t < off && best_key[t + off] < best_key[t]) best_key[t] = best_key[t + off];
            __syncthreads();
        }
        if (t == 0) {
            counters[1] += 1;
            if (best_key[0] == ~0ull) {
                // every slot was used in this call: serve from host memory, no fill
                for (int q = 0; q < 3; ++q)
                    out[p * 3 + q] = prm[0 + q] + (unsigned long long)e * prm[6 + q];
            } else {
                const int v = (int)(best_key[0] & 0xffffffffu);
                const int old = owner[v];
                if (old >= 0) table[old] = -1;
                owner[v] = e;
                table[e] = v;
                stamp[v] = cur;
                const int m = mc_sh++;
                miss[2 * m] = e;
                miss[2 * m + 1] = v;
                for (int q = 0; q < 3; ++q)
                    out[p * 3 + q] = prm[3 + q] + (unsigned long long)v * prm[6 + q];
            }
        }
        __syncthreads();
    }
    if (t == 0) *miss_count = mc_sh;
}

// Set-level plan for one layer and one step (single block, 256 threads). ids[0..n_pairs) are the step's routed
// experts (all tokens of the batch, 8 per token). Decides the whole step at once:
//  1. need[e] = cur for every routed expert; hits (resident before the step) refresh the stamp of their slot;
//     pair_hits = number of pairs whose expert was resident (counters[0]); the rest are counters[1].
//  2. missing = unique experts needed and not resident, taken in ascending id order (exclusive scan, rank r).
//  3. victims = LRU slots of [n_pin, n_slots) whose owner is not needed in this step, ordered by (stamp, slot);
//     miss r takes victim r for r < min(n_missing, n_eligible). Remaining misses are served from host memory.
//  4. out[p*3+q] = slot address (resident after the plan) or host-mapped address (unassigned miss).
//  miss[2r], miss[2r+1] = (expert, slot) of the r-th assigned miss; *miss_count = number assigned.
//  counters[2] += fills (unique experts copied this step), counters[3] += unique host-served experts.
// Limits: n_expert <= PLAN_MAX_EXPERT, n_slots - n_pin <= PLAN_MAX_SLOT (checked by the host).
#define PLAN_THREADS 256
#define PLAN_MAX_EXPERT 1024
#define PLAN_MAX_SLOT 512

extern "C" __global__ void cache_plan(const int* __restrict__ ids, int n_pairs, const unsigned long long* __restrict__ prm,
                                      int* __restrict__ table, int* __restrict__ owner, unsigned* __restrict__ stamp,
                                      unsigned* __restrict__ need, int n_expert, int n_slots, int n_pin, unsigned cur,
                                      unsigned long long* __restrict__ out, int* __restrict__ miss,
                                      int* __restrict__ miss_count, unsigned long long* __restrict__ counters)
{
    __shared__ int mexp[PLAN_MAX_EXPERT];
    __shared__ int red[PLAN_THREADS];
    __shared__ unsigned long long key[PLAN_MAX_SLOT];
    __shared__ int vic[PLAN_MAX_SLOT];
    __shared__ int s_pair_hits, s_nelig, s_nmiss;
    const int t = threadIdx.x;
    const int T = PLAN_THREADS;

    if (t == 0) { s_pair_hits = 0; s_nelig = 0; }
    __syncthreads();

    // 1. needed marks, resident pairs and their stamps (table is not written before the next barrier)
    for (int p = t; p < n_pairs; p += T) {
        const int e = ids[p];
        need[e] = cur;
        const int s = table[e];
        if (s >= 0) {
            stamp[s] = cur;
            atomicAdd(&s_pair_hits, 1);
        }
    }
    __syncthreads();

    // 2. missing experts: flag = needed and not resident; exclusive scan over experts (chunk per thread)
    const int C = (n_expert + T - 1) / T;
    const int lo_e = t * C;
    const int hi_e = min(lo_e + C, n_expert);
    int sum = 0;
    for (int e = lo_e; e < hi_e; ++e) sum += (need[e] == cur && table[e] < 0) ? 1 : 0;
    red[t] = sum;
    __syncthreads();
    for (int off = 1; off < T; off <<= 1) {
        const int v = (t >= off) ? red[t - off] : 0;
        __syncthreads();
        red[t] += v;
        __syncthreads();
    }
    int run = (t == 0) ? 0 : red[t - 1];
    if (t == T - 1) s_nmiss = red[T - 1];
    for (int e = lo_e; e < hi_e; ++e) {
        if (need[e] == cur && table[e] < 0) mexp[run++] = e;
    }
    __syncthreads();
    const int nmiss = s_nmiss;

    // 3. eligible LRU slots and their keys (stamp, slot); rank among eligible keys gives the victim order
    const int nlru = n_slots - n_pin;
    for (int i = t; i < nlru; i += T) {
        const int sl = n_pin + i;
        const int o = owner[sl];
        const bool elig = (o < 0) || (need[o] != cur);
        key[i] = elig ? (((unsigned long long)stamp[sl] << 32) | (unsigned)sl) : ~0ull;
        if (elig) atomicAdd(&s_nelig, 1);
    }
    __syncthreads();
    for (int i = t; i < nlru; i += T) {
        const unsigned long long k = key[i];
        if (k == ~0ull) continue;
        int r = 0;
        for (int j = 0; j < nlru; ++j) r += (key[j] < k) ? 1 : 0;
        if (r < nmiss) vic[r] = n_pin + i;
    }
    __syncthreads();
    const int nassign = min(nmiss, s_nelig);

    // 4. assignment: miss r -> victim r (experts evicted here are not needed in this step, so no race on table)
    for (int r = t; r < nassign; r += T) {
        const int e = mexp[r];
        const int v = vic[r];
        const int old = owner[v];
        if (old >= 0) table[old] = -1;
        owner[v] = e;
        table[e] = v;
        stamp[v] = cur;
        miss[2 * r] = e;
        miss[2 * r + 1] = v;
    }
    __syncthreads();

    // 5. addresses for every pair from the post-plan table
    for (int p = t; p < n_pairs; p += T) {
        const int e = ids[p];
        const int v = table[e];
        for (int q = 0; q < 3; ++q)
            out[p * 3 + q] = (v >= 0) ? prm[3 + q] + (unsigned long long)v * prm[6 + q]
                                      : prm[q] + (unsigned long long)e * prm[6 + q];
    }
    if (t == 0) {
        *miss_count = nassign;
        counters[0] += (unsigned long long)s_pair_hits;
        counters[1] += (unsigned long long)(n_pairs - s_pair_hits);
        counters[2] += (unsigned long long)nassign;
        counters[3] += (unsigned long long)(nmiss - nassign);
    }
}

// Bench/measurement only: copies the single miss idx of the plan (grid z = projection). One launch per miss, so
// "individual fills" can be timed against one batched fill. Reads the device miss count; no host decision.
extern "C" __global__ void cache_fill_one(const int* __restrict__ miss, const int* __restrict__ miss_count,
                                          const unsigned long long* __restrict__ prm, int idx)
{
    if (idx >= *miss_count) return;
    const int p = blockIdx.z;
    const unsigned long long bytes = prm[6 + p];
    const unsigned long long off = ((unsigned long long)blockIdx.x * FILL_THREADS + threadIdx.x) * FILL_CHUNK;
    if (off >= bytes) return;
    const int e = miss[2 * idx];
    const int v = miss[2 * idx + 1];
    const uint8_t* src = (const uint8_t*)(prm[0 + p] + (unsigned long long)e * bytes) + off;
    uint8_t* dst = (uint8_t*)(prm[3 + p] + (unsigned long long)v * bytes) + off;
    *(uint4*)dst = __ldg((const uint4*)src);
}

// Grid: x = chunks of the largest projection, y = miss index (upper bound n_pairs), z = projection.
// Copies expert bytes from the host-mapped tensor into the assigned slot. Reads the device-side miss count.
extern "C" __global__ void cache_fill(const int* __restrict__ miss, const int* __restrict__ miss_count,
                                      const unsigned long long* __restrict__ prm)
{
    const int m = blockIdx.y;
    if (m >= *miss_count) return;
    const int p = blockIdx.z;
    const unsigned long long bytes = prm[6 + p];
    const unsigned long long off = ((unsigned long long)blockIdx.x * FILL_THREADS + threadIdx.x) * FILL_CHUNK;
    if (off >= bytes) return;
    const int e = miss[2 * m];
    const int v = miss[2 * m + 1];
    const uint8_t* src = (const uint8_t*)(prm[0 + p] + (unsigned long long)e * bytes) + off;
    uint8_t* dst = (uint8_t*)(prm[3 + p] + (unsigned long long)v * bytes) + off;
    *(uint4*)dst = __ldg((const uint4*)src);
}

// Persistent fill (E12): `gridDim.x` blocks loop over the misses. Each thread issues 8 independent 16-byte loads from the
// host-mapped source before its stores, so PCIe reads stay in flight with few blocks. Copies the same bytes as cache_fill.
extern "C" __global__ void cache_fill_p(const int* __restrict__ miss, const int* __restrict__ miss_count,
                                        const unsigned long long* __restrict__ prm)
{
    const int n = *miss_count;
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    const unsigned long long gt = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    for (int m = 0; m < n; ++m) {
        const int e = miss[2 * m];
        const int v = miss[2 * m + 1];
        for (int p = 0; p < 3; ++p) {
            const unsigned long long bytes = prm[6 + p];
            const unsigned long long units = bytes >> 4;
            const uint4* src = (const uint4*)(prm[0 + p] + (unsigned long long)e * bytes);
            uint4* dst = (uint4*)(prm[3 + p] + (unsigned long long)v * bytes);
            for (unsigned long long u0 = gt; u0 < units; u0 += 8ull * stride) {
                uint4 r[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const unsigned long long u = u0 + (unsigned long long)k * stride;
                    r[k] = (u < units) ? __ldg(src + u) : make_uint4(0, 0, 0, 0);
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const unsigned long long u = u0 + (unsigned long long)k * stride;
                    if (u < units) dst[u] = r[k];
                }
            }
        }
    }
}

// Resident-first split of one wave (single block, 256 threads; wave = uniq[u_base .. u_base + min(wave_len, *nuniq - u_base))).
// An expert of the wave is a miss when the lookup of this call assigned it a slot (an entry of miss[0..*miss_count)).
// Resident experts are written in wave order to uniq_res[0..*n_res), missed experts to uniq_miss[0..*n_miss). The
// moe_b expert kernels read these compacted lists (their own `uniq`/`nuniq` arguments), so the resident group can run
// before the fill of the missed group has landed. wave_len <= 256 (the host guarantees it: at most 256 experts per call).
#define ORDER_THREADS 256
#define ORDER_MAX_EXPERT 1024

extern "C" __global__ void cache_order(const int* __restrict__ uniq, const int* __restrict__ nuniq, int u_base, int wave_len,
                                       const int* __restrict__ miss, const int* __restrict__ miss_count,
                                       int* __restrict__ uniq_res, int* __restrict__ uniq_miss,
                                       int* __restrict__ n_res, int* __restrict__ n_miss)
{
    __shared__ unsigned char mflag[ORDER_MAX_EXPERT];
    __shared__ int sc[ORDER_THREADS];
    __shared__ int nw_sh;
    const int t = threadIdx.x;
    for (int i = t; i < ORDER_MAX_EXPERT; i += ORDER_THREADS) mflag[i] = 0;
    if (t == 0) {
        int nw = *nuniq - u_base;
        if (nw > wave_len) nw = wave_len;
        nw_sh = nw < 0 ? 0 : nw;
    }
    __syncthreads();
    const int nw = nw_sh;
    const int nm = *miss_count;
    for (int m = t; m < nm; m += ORDER_THREADS) mflag[miss[2 * m]] = 1;
    __syncthreads();

    int e = -1;
    int is_res = 0;
    if (t < nw) {
        e = uniq[u_base + t];
        is_res = mflag[e] ? 0 : 1;
    }
    sc[t] = is_res;
    __syncthreads();
    for (int off = 1; off < ORDER_THREADS; off <<= 1) {
        const int v = (t >= off) ? sc[t - off] : 0;
        __syncthreads();
        sc[t] += v;
        __syncthreads();
    }
    const int incl = sc[t];            // residents in [0, t] (inclusive scan)
    const int total_res = sc[ORDER_THREADS - 1];
    if (t < nw) {
        if (is_res) uniq_res[incl - 1] = e;     // residents before t are incl - 1
        else uniq_miss[t - incl] = e;           // misses before t are t - (residents before t) = t - incl
    }
    if (t == 0) {
        *n_res = total_res;
        *n_miss = nw - total_res;
    }
}

// Whole-call wave search (one block, 256 threads), replacing the per-wave chain mb_wave_ids -> cache_lookup -> cache_order
// of the resident-first path. Wave w (w < nwaves) = uniq[w * wsz .. + wl), wl = min(wsz, *nuniq - w * wsz). An empty wave
// (wl = 0) has the pad expert uniq[last non-empty base] as its only expert, and every pair is a pad event (as mb_wave_ids).
// Per wave, the same policy and the same state as one cache_lookup call with protect = 1 over that wave's pair ids, but
// decided per expert instead of per pair:
//  - cur_w = call0 + w + 1 (the stamp of the w-th lookup of the call, as the per-pair path numbers its calls);
//  - protect: every resident expert of the wave refreshes its slot's stamp before any miss;
//  - misses are ordered by their first pair event (the lowest pair index whose id is the expert, or, for the wave's first
//    expert, any pad pair) and the r-th miss takes the r-th least recently used untouched slot in (stamp, slot) order
//    among slots [lo, n_slots); a miss without a victim is served from host memory (out = host address, no fill);
//  - out[p * 3 + q] for the pairs of the wave's experts (each pair belongs to one wave, so it is written once);
//  - counters[0] += pair hits, counters[1] += pair misses of the walk (pads included, as cache_lookup counts them).
// Outputs per wave w: wmiss[w * 256 * 2 ...] = (expert, slot) per assigned miss in miss order, wmiss_n[w] = count;
// uniq_res[w * 256 ...] / n_res[w] and uniq_miss[w * 256 ...] / n_miss[w]: the wave's resident and missed experts
// (assigned miss) in wave order, as cache_order writes them. Requires n_expert <= 256, wsz <= 256, n_slots - lo <= 512.
#define WAVE_THREADS 256
#define WAVE_MAX_SLOT 512
#define WAVE_LIST 256

extern "C" __global__ void cache_waves(const int* __restrict__ uniq, const int* __restrict__ nuniq,
                                       const int* __restrict__ ids, int np, int wsz, int nwaves, unsigned call0,
                                       const unsigned long long* __restrict__ prm, int* __restrict__ table,
                                       int* __restrict__ owner, unsigned* __restrict__ stamp, int n_slots, int lo,
                                       unsigned long long* __restrict__ out, int* __restrict__ wmiss,
                                       int* __restrict__ wmiss_n, int* __restrict__ uniq_res, int* __restrict__ uniq_miss,
                                       int* __restrict__ n_res, int* __restrict__ n_miss,
                                       unsigned long long* __restrict__ counters)
{
    __shared__ unsigned char inW[256];      // expert is in this wave (non-empty wave)
    __shared__ int kmap[256];              // expert -> position k in the wave's expert list
    __shared__ int se[256];                // the wave's experts (k < ns); k = 0 also takes the pad events
    __shared__ int fp[256];                // lowest pair index of the events of se[k]
    __shared__ int ev[256];                // pair events of se[k]
    __shared__ int rk[256];                // rank of a miss by fp (-1 = resident at the start)
    __shared__ unsigned char asg[256];     // miss assigned a slot in this wave
    __shared__ unsigned long long key[WAVE_MAX_SLOT];
    __shared__ int vic[WAVE_LIST];
    __shared__ int s_M, s_nelig, s_miss, s_nasg;

    const int t = threadIdx.x;
    const int nu = *nuniq;
    if (nu <= 0) return;
    const int last_base = ((nu - 1) / wsz) * wsz;
    const int nlru = n_slots - lo;

    for (int w = 0; w < nwaves; ++w) {
        const unsigned cur = call0 + (unsigned)w + 1u;
        const int ub = w * wsz;
        int wl = nu - ub;
        if (wl > wsz) wl = wsz;
        if (wl < 0) wl = 0;
        const int ns = wl > 0 ? wl : 1;

        inW[t] = 0;
        kmap[t] = -1;
        fp[t] = 0x7fffffff;
        ev[t] = 0;
        asg[t] = 0;
        rk[t] = -1;
        if (t == 0) { s_M = 0; s_nelig = 0; s_miss = 0; s_nasg = 0; }
        __syncthreads();
        if (wl > 0) {
            for (int k = t; k < wl; k += WAVE_THREADS) { se[k] = uniq[ub + k]; }
        } else if (t == 0) {
            se[0] = uniq[last_base];
        }
        __syncthreads();
        if (wl > 0 && t < wl) { inW[se[t]] = 1; kmap[se[t]] = t; }
        __syncthreads();

        // protect: resident experts of the wave are touched before any miss
        for (int k = t; k < ns; k += WAVE_THREADS) {
            const int s = table[se[k]];
            if (s >= 0) stamp[s] = cur;
        }
        __syncthreads();

        // pair events: first pair index and count per position k
        for (int p = t; p < np; p += WAVE_THREADS) {
            const int e = ids[p];
            const int k = (wl > 0 && inW[e]) ? kmap[e] : 0;
            atomicMin(&fp[k], p);
            atomicAdd(&ev[k], 1);
        }
        // misses: table[se[k]] < 0 after the protect pass (no table writes yet)
        for (int k = t; k < ns; k += WAVE_THREADS) {
            if (table[se[k]] < 0) { rk[k] = 0; atomicAdd(&s_M, 1); }
        }
        __syncthreads();
        // rank of each miss by first event (fp values are distinct: each pair is one event)
        for (int k = t; k < ns; k += WAVE_THREADS) {
            if (rk[k] < 0) continue;
            int r = 0;
            for (int j = 0; j < ns; ++j) r += (rk[j] >= 0 && fp[j] < fp[k]) ? 1 : 0;
            rk[k] = r;
        }
        // eligible LRU slots: stamp != cur after the protect pass
        for (int i = t; i < nlru; i += WAVE_THREADS) {
            const int sl = lo + i;
            const unsigned st = stamp[sl];
            if (st != cur) {
                key[i] = ((unsigned long long)st << 32) | (unsigned)sl;
                atomicAdd(&s_nelig, 1);
            } else {
                key[i] = ~0ull;
            }
        }
        __syncthreads();
        // victim r = the r-th smallest eligible key
        for (int i = t; i < nlru; i += WAVE_THREADS) {
            const unsigned long long ki = key[i];
            if (ki == ~0ull) continue;
            int r = 0;
            for (int j = 0; j < nlru; ++j) r += (key[j] < ki) ? 1 : 0;
            if (r < s_M) vic[r] = lo + i;
        }
        __syncthreads();
        const int nelig = s_nelig;
        // assignment: rank r miss -> victim r (victims are untouched slots; their owners are not in this wave)
        for (int k = t; k < ns; k += WAVE_THREADS) {
            const int r = rk[k];
            if (r < 0 || r >= nelig) continue;
            const int e = se[k];
            const int v = vic[r];
            const int old = owner[v];
            if (old >= 0) table[old] = -1;
            owner[v] = e;
            table[e] = v;
            stamp[v] = cur;
            wmiss[w * 2 * WAVE_LIST + 2 * r] = e;
            wmiss[w * 2 * WAVE_LIST + 2 * r + 1] = v;
            asg[k] = 1;
            atomicAdd(&s_nasg, 1);
        }
        __syncthreads();

        // counters and per-wave lists (thread 0 for the lists: at most 256 entries)
        int m_k = 0;
        for (int k = t; k < ns; k += WAVE_THREADS) {
            if (rk[k] >= 0) m_k += asg[k] ? 1 : ev[k];   // a miss: one event if assigned, every event if host-served
        }
        atomicAdd(&s_miss, m_k);
        __syncthreads();
        if (t == 0) {
            const int misses = s_miss;
            counters[0] += (unsigned long long)(np - misses);
            counters[1] += (unsigned long long)misses;
            wmiss_n[w] = s_nasg;
            int nr = 0, nm = 0;
            for (int k = 0; k < wl; ++k) {
                if (asg[k]) uniq_miss[w * WAVE_LIST + nm++] = se[k];
                else uniq_res[w * WAVE_LIST + nr++] = se[k];
            }
            n_res[w] = nr;
            n_miss[w] = nm;
        }
        // addresses of the wave's own pairs (table is final for these experts)
        for (int p = t; p < np; p += WAVE_THREADS) {
            const int e = ids[p];
            if (wl > 0 && inW[e]) {
                const int s = table[e];
                for (int q = 0; q < 3; ++q)
                    out[p * 3 + q] = (s >= 0) ? prm[3 + q] + (unsigned long long)s * prm[6 + q]
                                              : prm[q] + (unsigned long long)e * prm[6 + q];
            }
        }
        __syncthreads();
    }
}
