#!/bin/bash
# gpuwin.sh PART...: feasibility of MCTS on the GTX 1080 Ti; every part under the shared lock, ten minutes at most, power limit untouched.
cd ~/agent-runs/mcts-gpu1080 || exit 1; export LD_LIBRARY_PATH=$HOME/cuda-12.8/lib64
U=experiments/gumbel-search/target/release/mcts_uci; L=$PWD/experiments/gpu-eval/libgeval.so
export MCTS_NET=nets/policy-2048-long.mcn MCTS_VNET=nets/own-B.bin MCTS_QMODE=1 MCTS_ROOTPUCT=1 MCTS_NRESOLVE=1 MCTS_NNUE_SCALE=309 MCTS_VSPREAD=1.0 MCTS_VREF=0.25 MCTS_PTEMP=1.2 MCTS_XCLIP=10 MCTS_EARLYSTOP=0 MCTS_CONVERT=0
P=("r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10" "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 9" "2r2rk1/1bqnbppp/pp1ppn2/8/2PNP3/1PN1BP2/P2Q2PP/2RR1BK1 w - - 0 15")
search() { # LABEL NODES: positions per second over the three positions, after a warm-up
  { echo uci; echo isready; for f in "${P[@]}"; do echo ucinewgame; echo "position fen $f"; echo "go nodes $2"; done; echo quit; } | $PIN $U 2> err.txt | awk -v l="$1" '/^info depth/{for(i=1;i<NF;i++){if($i=="nodes")n+=$(i+1);if($i=="time")t+=$(i+1)}}END{printf "%-34s %8d evaluations %7d ms %8.0f evaluations/s\n",l,n,t,n/t*1000}'; grep -v "mean batch\|GpuStats\|^ *$" err.txt | head -3; }
part() { case $1 in
  parity) for b in 64 1024; do MCTS_GPU=$L MCTS_BATCH=$b $U gpuparity; done;;
  shapes) experiments/gpu-eval/gpu-bench 0.3 64,256,1024,4096 mlp 2048 256 mlp 4096 512 mlp 8192 1024 mlp 16384 2048; experiments/gpu-eval/gpu-bench 0.3 64,256,1024 conv 64 3 conv 128 6 attn 128 4;;
  search) for r in 1 2; do for b in 64 128 256 512 1024 2048 4096; do MCTS_GPU=$L MCTS_BATCH=$b MCTS_BDEPTH=2 search "round $r gpu batch $b x 2" 300000; done
      for t in 1 4 6; do MCTS_THREADS=$t search "round $r cpu $t threads" 300000; done; done;;
  extra) for x in 4096x512 8192x1024 16384x2048; do for b in 256 1024 4096; do GEVAL_EXTRA=$x MCTS_GPU=$L MCTS_BATCH=$b MCTS_BDEPTH=2 search "with $x, batch $b x 2" 300000; done; done
      MCTS_DEBUG=1 MCTS_GPU=$L MCTS_BATCH=256 MCTS_BDEPTH=2 $U < <(printf 'uci\nisready\nposition fen %s\ngo nodes 300000\nquit\n' "${P[0]}") 2>&1 | grep -i "batch\|stats" | tail -3;;
  cpu) for t in 1 4 6; do MCTS_THREADS=$t search "cpu $t threads" 100000; done; for b in 64 1024; do MCTS_BATCH=$b search "cpu, batch $b, one thread" 100000; done;;
esac; }
if [ "$1" = cpu ]; then part cpu; exit; fi
# NOLOCK=1: the coordinator runs it while the paused trainer keeps the lock; LOG: the whole run, stopped after 9 minutes
if [ -n "${LOG:-}" ]; then L2=$LOG; unset LOG; exec timeout -k 10 540 "$0" "$@" > "$L2" 2>&1; fi
[ -n "${NOLOCK:-}" ] || { exec 9> ~/agent-runs/nets-gpu.lock; flock -n 9 || { echo "GPU lock taken"; exit 1; }; }
/usr/lib/wsl/lib/nvidia-smi --query-gpu=utilization.gpu,memory.used,power.limit --format=csv,noheader; uptime
echo "start $(date -u +%T)"; for p in "$@"; do echo "== $p"; export -f part search 2>/dev/null; part $p; done; uptime; echo "end $(date -u +%T)"
