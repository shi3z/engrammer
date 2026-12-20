// Kernels for the P5 PCIe measurements (examples/p5_pcie.rs, examples/p5_fill.rs). Built with
//   nvcc -arch=sm_86 -cubin -O3 -o $CLAUDE_JOB_DIR/tmp/p5/p5_kernels.cubin crates/gpu/examples/p5_kernels.cu
#include <stdint.h>

// Dependent FMA chain per thread: compute-only load, no memory traffic.
extern "C" __global__ void p5_busy_fma(float* out, int iters)
{
    float a = 1e-6f * threadIdx.x, b = 1.000001f, c = 0.5f;
    for (int i = 0; i < iters; ++i) {
        a = fmaf(a, b, c);
        b = fmaf(b, 0.9999999f, 1e-9f);
        c = fmaf(c, a, 1e-7f);
    }
    if (a == 1234.5f) out[0] = a + b + c;   // keeps the chain alive
}

// Streams `passes` times over `units` 16-byte units of device memory (device-local DRAM traffic).
extern "C" __global__ void p5_busy_mem(const uint4* __restrict__ src, unsigned long long units, int passes,
                                       unsigned int* sink)
{
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    const unsigned long long gt = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int acc = 0;
    for (int p = 0; p < passes; ++p) {
        for (unsigned long long u = gt; u < units; u += stride) {
            uint4 v = __ldg(src + u);
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    sink[gt] = acc;   // one write per thread (sink has gridDim.x * blockDim.x entries)
}

// Reads `units` 16-byte units from a host-mapped (zero-copy) buffer, 8 loads in flight per thread.
// Writes one word per thread to `sink` so the loads are not removed.
extern "C" __global__ void p5_read_mapped(const uint4* __restrict__ src, unsigned long long units,
                                          unsigned int* sink)
{
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    const unsigned long long gt = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int acc = 0;
    for (unsigned long long u0 = gt; u0 < units; u0 += 8ull * stride) {
        uint4 r[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const unsigned long long u = u0 + (unsigned long long)k * stride;
            r[k] = (u < units) ? __ldg(src + u) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) acc ^= r[k].x ^ r[k].y ^ r[k].z ^ r[k].w;
    }
    sink[gt] = acc;
}
