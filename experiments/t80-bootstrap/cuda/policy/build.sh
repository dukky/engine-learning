#!/bin/bash
# Builds libpolicy.so. Needs a CUDA 12 toolkit (CUDA 13 dropped Pascal); no root.
cd "$(dirname "$0")" && exec "${CUDA_HOME:-$HOME/cuda-12.8}/bin/nvcc" -O3 -arch=sm_61 -shared -Xcompiler -fPIC -o libpolicy.so kernels.cu
