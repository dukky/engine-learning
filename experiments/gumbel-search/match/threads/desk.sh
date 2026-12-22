#!/bin/bash
# Thread scaling of the MCTS engine and of Rustduck's Lazy SMP on a 6-core, 12-thread machine
# that runs nothing else (all 12 cpus!). Stages, each restartable (finished matches are skipped):
#   desk.sh speed    ~30 min  nodes/s at 1, 2, 4, 6, 8, 12 threads and 2 threads on one core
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
  python3 $H/speed.py --cmd "$M" --reps 5 --ms 2000 --out $OUT/speed-mcts.jsonl | tee $OUT/speed-mcts.txt
  python3 $H/speed.py --cmd "$R" --reps 5 --ms 2000 --out $OUT/speed-rd.jsonl | tee $OUT/speed-rd.txt ;;
pilot)
  PRE=pilot-; G=6 FIRST=5000
  for x in "2 $ONE 3" "12 $ALL 1"; do set -- $x; T=$1 CPUS=$2 CONC=$3; smp mcts $M 16; smp rd $R 256; done ;;
games)
  # Rounds of quarter matches, so that an early stop leaves every row with the same share.
  for q in 1 2 3 4; do
    for x in "2 $ONE 3 100" "4 $ONE 1 60" "6 $ONE 1 60" "12 $ALL 1 60"; do set -- $x
      T=$1 CPUS=$2 CONC=$3 G=$4 FIRST=$((q * 200)) PRE=q$q-
      smp mcts $M 16; smp rd $R 256
    done
  done ;;
rating)
  for a in $MT/anchors/*; do n=$(basename $a)
    m r1-$n $ONE 6 100 2000 $M "proto=uci tc=$TC option.Threads=1" $a "proto=uci tc=$TC option.Hash=64"
    m r12-$n $ALL 1 100 2000 $M "proto=uci tc=$TC option.Threads=12" $a "proto=uci tc=$TC option.Hash=64"
  done ;;
*) sed -n 2,11p "$0"; exit 64 ;;
esac
