# question 76. D: the folder with b-cuda (Lc0 v0.32.1, CUDA build), nets, el (this repository, built with ci-build.sh), venv
D=${D:-$HOME/agent-runs/lc0-1080}; EL=$D/el; T80=$EL/experiments/t80-bootstrap; M=$EL/experiments/gumbel-search/match
export PATH=$D/venv/bin:$PATH LD_LIBRARY_PATH=$HOME/cuda-12.8/lib64
OURS() { echo "env MCTS_NET=$EL/policy.mcn MCTS_VNET=$EL/own-K186.bin $(cat $T80/played-settings.txt) MCTS_THREADS=$1 $EL/mcts"; }
LC0() { echo "$D/b-cuda/lc0 --weights=$D/nets/$1.pb.gz"; }
# the card and the CPU must be ours: exit 75 if a trainer or other work holds the card (another user of it: over 15% busy)
card_free() {
  local busy
  if pgrep -f '[n]nue-trainer' > /dev/null; then echo "a trainer is running: not started"; exit 75; fi
  busy=$(for i in 1 2 3; do /usr/lib/wsl/lib/nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits; sleep 1; done | sort -n | head -1)
  [ "$busy" -le 15 ] || { echo "the card is ${busy}% busy: not started"; exit 75; }
}
