#!/bin/bash
# Thread scaling of the MCTS engine and of Rustduck's Lazy SMP on a 6-core, 12-thread machine
# that runs nothing else (all 12 cpus!). Stages, each restartable (finished matches are skipped):
#   desk.sh speed    ~27 min  nodes/s at 1, 2, 4, 6, 8, 12 threads and 2 threads on one core
#   desk.sh limits   ~2 min  hardware counters of the MCTS engine at 1, 6 and 12 threads
#   desk.sh pilot    ~10 min  a few games of every kind: time losses, crashes, game length
#   desk.sh games    ~6 h     T threads against 1 at equal time, both engines alternately
#   desk.sh rating   ~1.5 h   MCTS with 1 and 12 threads against 1-thread CCRL-rated anchors
# With T <= 6 every search thread has a core of its own (cpus 0,2,..,10).
set -e
export MT=${MT:-$HOME/agent-runs/mcts-threads}
export FASTCHESS=${FASTCHESS:-$HOME/agent-runs/gpu1221/games/fastchess} BOOK=${BOOK:-$HOME/agent-runs/gpu1221/games/UHO_Lichess_4852_v1.epd} OUT=$MT/out
H=$(cd "$(dirname "$0")" && pwd); M=$H/mcts.sh; R=$MT/rustduck
TC=${TC:-5+0.05}; ONE=0,2,4,6,8,10; ALL=0-11
load=$(cut -d' ' -f1 /proc/loadavg); [ "${load%.*}" -lt 1 ] || [ -n "$FORCE" ] || { echo "load is $load: the machine is not idle"; exit 1; }
mkdir -p "$OUT"
m() { # NAME CPUS CONC GAMES OPENING A "each" B "each"
  [ -e "$OUT/$PRE$1.done" ] && return 0
  "$H/match.sh" "$PRE$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$9" && touch "$OUT/$PRE$1.done"
}
smp() { # ENGINE COMMAND HASH: T threads against 1
  local o="proto=uci option.Hash=$3 tc=$TC"
  m $1-t$T $CPUS $CONC $G $FIRST "$2" "$o option.Threads=$T" "$2" "$o option.Threads=1"
}
case "$1" in
speed)
  python3 $H/speed.py --cmd "$M" --hash 5500 --threads 1,1s,2,4,6,8,12,2s,6p,12p --out $OUT/speed-mcts.jsonl | tee $OUT/speed-mcts.txt
  python3 $H/speed.py --cmd "$R" --out $OUT/speed-rd.jsonl | tee $OUT/speed-rd.txt ;;
limits) # user cycles and instructions per simulation: more cycles at equal instructions = memory
  P=${PERF:-$HOME/agent-runs/speed/perf}
  for t in 1 6 12 1 6 12; do c=$ONE; [ $t = 12 ] && c=$ALL
    (printf 'uci\nsetoption name Threads value %d\nisready\nposition fen r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10\ngo movetime 5000\n' $t; sleep 7; echo quit) |
      taskset -c $c $P stat -x, -e cycles:u,instructions:u,cache-misses:u,context-switches $M 2>&1 | grep -E '^par|^info|cycles|instr|cache|context' | sed "s/^/T$t /"
  done | tee $OUT/limits.txt ;;
pilot)
  PRE=pilot-; G=6 FIRST=5000
  for x in "2 $ONE 3" "12 $ALL 1"; do set -- $x; T=$1 CPUS=$2 CONC=$3; smp mcts $M 5500; smp rd $R 256; done ;;
games)
  # Rounds of quarter matches, so that an early stop leaves every row with the same share.
  for q in 1 2 3 4; do PRE=q$q-
    # the shared tree with one thread against the sequential search: not scaling, its own row
    m mcts-1s $ONE 6 100 $((q * 200)) $M "args=shared proto=uci option.Hash=5500 tc=$TC" $M "proto=uci option.Hash=5500 tc=$TC"
    for x in "2 $ONE 3 100" "4 $ONE 1 60" "6 $ONE 1 60" "12 $ALL 1 60"; do set -- $x
      T=$1 CPUS=$2 CONC=$3 G=$4 FIRST=$((q * 200))
      smp mcts $M 5500; smp rd $R 256
    done
  done ;;
rating)
  for a in $MT/anchors/*; do n=$(basename $a)
    m r1-$n $ONE 6 100 2000 $M "proto=uci tc=$TC option.Threads=1" $a "proto=uci tc=$TC option.Hash=64"
    m r12-$n $ALL 1 ${R12:-80} 2000 $M "proto=uci tc=$TC option.Threads=12" $a "proto=uci tc=$TC option.Hash=64"
  done ;;
*) sed -n 2,12p "$0"; exit 64 ;;
esac
