#!/bin/bash
# threads.sh ENGINE [ROUNDS]: positions a second with 1, 2 and 4 threads, the compact tree against the old shared one, in turn.
# The settings (MCTS_NET and so on) come from the environment. 41 games, two searches each, 60,000 simulations a thread.
e=$1; p=$(dirname "$0")/positions.txt
run() { # threads fast
  (echo uci; echo isready; head -123 "$p" | sed "s/^position.*/&\ngo nodes $((60000 * $1))/" ; echo quit) | MCTS_THREADS=$1 MCTS_FAST=$2 MCTS_PAR=$([ "$2" = 0 ] && echo 1 || echo 0) "$e" 2> /dev/null |
    awk '/^info depth/{for(i=1;i<=NF;i++){if($i=="nodes")n+=$(i+1);if($i=="time")t+=$(i+1)}}END{printf "%.0f ", n*1000/t}'
}
echo "threads: new old, positions/s"
for r in $(seq "${2:-3}"); do for t in 1 2 4; do echo "$t: $(run $t 1) $(run $t 0)"; done; done
