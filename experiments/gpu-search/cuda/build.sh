#!/bin/sh
# cuda/build.sh cuda|emu WIDTH   (0 = no net). emu needs only a C++ compiler; run it from gpu-search/.
# DEFS adds compiler flags, TAG a suffix to the binary.
set -e
cd "$(dirname "$0")/.."; mkdir -p bin
w=${2:-256}; real=""; [ "$w" != 0 ] && real=-DREAL_NET
extra=""; [ "$w" = rd ] && { w=1536; real=-DREAL_NET; extra="-DRD_NET"; }
if [ "$w" = rds ]; then  # Rustduck's whole search
  case $1 in
    cuda) exec ${NVCC:-nvcc} -std=c++17 -O3 -DNETW=0 $DEFS --fmad=false cuda/rdsearch.cu -o bin/rdsearch$TAG ;;
    game) exec ${CXX:-c++} -std=c++17 -O2 -DNETW=0 -DGPU_EMU -DGPU_WARP -DRG_WARPGAME -DNF_GENERAL $DEFS -w -ffp-contract=off -x c++ cuda/rdsearch.cu -o bin/rdsearch_game$TAG ;;  # a warp a game
    emu) exec ${CXX:-c++} -std=c++17 -O3 -DNETW=0 -DGPU_EMU $DEFS -ffp-contract=off -x c++ cuda/rdsearch.cu -o bin/rdsearch_emu ;;
    warp) exec ${CXX:-c++} -std=c++17 -O2 -DNETW=0 -DGPU_EMU -DGPU_WARP -D_XOPEN_SOURCE=700 -D_DARWIN_C_SOURCE $DEFS -Wno-deprecated-declarations -ffp-contract=off -x c++ cuda/rdsearch.cu -o bin/rdsearch_warp ;;
  esac
fi
case $1 in
  cuda) ${NVCC:-nvcc} -std=c++17 -O3 -DNETW=$w $real $extra $DEFS --fmad=false cuda/search.cu -o bin/search_cuda$2$TAG ;;
  emu) ${CXX:-c++} -std=c++17 -O3 -DNETW=$w $real $extra -DGPU_EMU -ffp-contract=off -x c++ cuda/search.cu -o bin/search_emu$2 ;;
  memtest) ${NVCC:-nvcc} -std=c++17 -O3 -DNETW=$w $real cuda/memtest.cu -o bin/memtest$w ;;
  *) echo "usage: $0 cuda|emu WIDTH" >&2; exit 2 ;;
esac
