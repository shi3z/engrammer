#!/bin/sh
# Builds every kernel family to a sm_86 cubin (RTX 3090). Run from anywhere.
set -e
cd "$(dirname "$0")"
NVCC=${NVCC:-/usr/local/cuda-12.8/bin/nvcc}
for src in *.cu; do
  out="${src%.cu}.cubin"
  "$NVCC" -cubin -arch=sm_86 -O3 -std=c++17 -o "$out" "$src"
  echo "built $out"
done
