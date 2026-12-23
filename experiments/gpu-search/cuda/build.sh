#!/bin/sh
# cuda/build.sh cuda|emu WIDTH   (0 = no net). emu needs only a C++ compiler; run it from gpu-search/.
set -e
cd "$(dirname "$0")/.."; mkdir -p bin
w=${2:-256}; real=""; [ "$w" != 0 ] && real=-DREAL_NET
case $1 in
  cuda) ${NVCC:-nvcc} -std=c++17 -O3 -DNETW=$w $real cuda/search.cu -o bin/search_cuda$w ;;
  emu) ${CXX:-c++} -std=c++17 -O3 -DNETW=$w $real -DGPU_EMU -x c++ cuda/search.cu -o bin/search_emu$w ;;
  memtest) ${NVCC:-nvcc} -std=c++17 -O3 -DNETW=$w $real cuda/memtest.cu -o bin/memtest$w ;;
  *) echo "usage: $0 cuda|emu WIDTH" >&2; exit 2 ;;
esac
