// Kernel family: linattn. Entry points are extern "C" __global__ functions.
#include <cuda_runtime.h>
extern "C" __global__ void linattn_probe(float* p) { if (threadIdx.x == 0 && blockIdx.x == 0) p[0] = 1.0f; }
