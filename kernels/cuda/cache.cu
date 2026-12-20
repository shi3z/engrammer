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
// Output of cache_lookup: out[pair * 3 + p] = device address the MoE kernel must read for that (pair, projection):
// the slot when resident (hit or just-assigned miss), or the zero-copy host-mapped address when no slot is available.
#include <stdint.h>

#define LOOKUP_THREADS 256
#define FILL_THREADS 256
#define FILL_CHUNK 16  // bytes per thread per iteration (uint4)

// One block. For each pair in order: hit -> refresh LRU stamp; miss -> evict the least recently used slot that was not
// touched in this call, assign it, and append (expert, slot) to the miss list. counters[0] += hits, counters[1] += misses.
extern "C" __global__ void cache_lookup(const int* __restrict__ ids, int n_pairs, const unsigned long long* __restrict__ prm,
                                        int* __restrict__ table, int* __restrict__ owner, unsigned* __restrict__ stamp,
                                        int n_slots, unsigned cur, unsigned long long* __restrict__ out,
                                        int* __restrict__ miss, int* __restrict__ miss_count,
                                        unsigned long long* __restrict__ counters)
{
    __shared__ unsigned long long best_key[LOOKUP_THREADS];
    __shared__ int e_sh, slot_sh, mc_sh;
    const int t = threadIdx.x;
    if (t == 0) mc_sh = 0;
    __syncthreads();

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
        for (int s = t; s < n_slots; s += LOOKUP_THREADS) {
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
