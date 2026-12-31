#!/bin/bash
# nodes a second of Lc0 on 8 cores
cd ~/cores1231/el/experiments/gumbel-search/match; . cores/env.sh; O=~/cores1231/el/opp; P="--ms 4000 --pin 0,1,2,3,4,5,6,7"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
L() { echo "$O/lc0-dnnl --weights=$O/$1.pb.gz"; }
r() { timeout 60 python3 speeds.py "$@" || true; }
for t in 1 2 4 8; do for m in 0 8 16 32; do r $P --cmd "791556 T$t batch $m: $(L 791556) | Threads=$t | MinibatchSize=$m"; done; done
for t in 8; do for m in 64 128; do r $P --cmd "791556 T$t batch $m: $(L 791556) | Threads=$t | MinibatchSize=$m"; done; done
for m in 8 32 64; do r $P --cmd "791556 mux8 batch $m: $(L 791556) | Backend=multiplexing | BackendOptions=backend=blas,threads=8 | Threads=8 | MinibatchSize=$m"; done
export OMP_NUM_THREADS=8
for t in 1 2; do for m in 0 16 32 64; do r $P --cmd "791556 T$t omp8 batch $m: $(L 791556) | Threads=$t | MinibatchSize=$m"; done; done
export OMP_NUM_THREADS=4
for m in 0 16 32; do r $P --cmd "791556 T2 omp4 batch $m: $(L 791556) | Threads=2 | MinibatchSize=$m"; done
export OMP_NUM_THREADS=1
for n in 744204 42850; do r $P --cmd "$n T8 batch 32: $(L $n) | Threads=8 | MinibatchSize=32"; r --ms 4000 --pin 0 --cmd "$n T1: $(L $n) | Threads=1"; done
r --ms 4000 --pin 0 --cmd "791556 T1: $(L 791556) | Threads=1"
echo LCDONE
