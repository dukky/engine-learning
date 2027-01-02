#!/bin/bash
# order.sh ENGINE NET.mcn WIDTH SECONDS: the tuned order of a policy net's units, written beside it as NET.mcn.order (it changes no result, only the speed: about 20% of layer 2).
# The engine's settings (MCTS_VNET, played-settings.txt) come from the environment. Two processes of it must not write the same net's order at once.
set -euo pipefail
unset MCTS_BIGAT MCTS_BIGNET  # (one net at a time)
e=$(realpath "$1") n=$(realpath "$2") w=$3 s=$4; cd "$(dirname "$0")"; P=../../gumbel-search/match/speed/positions.txt; T=$(mktemp -d)
cargo build -q --release
MCTS_NET=$n MCTS_NEEDORDER=0 "$e" units 4000 6 "$T/train" < <(grep ^position $P | awk 'NR % 4')
MCTS_NET=$n MCTS_NEEDORDER=0 "$e" units 4000 6 "$T/test" < <(grep ^position $P | awk '!(NR % 4)')
UNITS=$w ./target/release/regroup "$s" "$T/train" "$T/o16" "$T/test"
python3 order_file.py "$n" "$T/o16" "$T/order"; cp "$T/order" "$n.order"
MCTS_NET=$n MCTS_NEEDORDER=1 "$e" < <(printf 'uci\nisready\nposition startpos\ngo nodes 500\nquit\n') | grep -q '^bestmove' && echo "ORDER OK $n.order $(sha256sum < "$n.order" | cut -c1-64)" || { echo "ORDER FAILED: the engine does not take it"; exit 1; }
