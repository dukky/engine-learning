# questions 120 to 126. L: this job's folder (el: this repository; rd: Rustduck; bin: the two engines built here); C: the folder of 31 December with the CUDA build of Lc0 v0.32.1 and its nets
L=${L:-$HOME/agent-runs/leela}; C=${C:-$HOME/agent-runs/lc0-1080}; G=$HOME/agent-runs/gpu-search
export L C G HERE="$L/el/experiments/gpu-eval/lc0-card" LD_LIBRARY_PATH=$HOME/cuda-12.8/lib64 PY=$C/venv/bin/python
ELSHA=4387a508a5283adf156ecdae9c31678ceb64a549 RDSHA=b6ad5b6485363476fb292636684f00a4bb383f82
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$L/job.log"; }
memory() { awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo; }
disk() { df --output=avail -BG / | tail -1 | tr -dc 0-9; }
# is a CUDA trainer on the card? (as in turn.sh)
trainer() { local p; for p in $(pgrep nnue-trainer); do grep -q libcuda /proc/$p/maps 2>/dev/null && return 0; done; return 1; }
# has anybody card.lock open, holding it or waiting for it? (turn.sh waits with it open; /proc/locks does not show a lock whose `flock` has ended)
lock_users() { local f; for f in /proc/[0-9]*/fd/9; do [ "$(readlink "$f" 2>/dev/null)" = "$G/card.lock" ] && return 0; done; return 1; }
