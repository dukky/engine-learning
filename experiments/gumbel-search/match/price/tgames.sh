# T1 and T2 in turns of 20 pairs, one game on each core, until time runs out
cd ~/agents/mcts-policy; . ./env.sh; mkdir -p g; cd py; P=../venv/bin/python
for i in $(seq 0 7); do for a in "T1 rows-1024" "T2 rows-2048"; do set -- $a
  $P tc_match.py --a "env MCTS_NET=$N/$2.mcn ../e9" --b "env MCTS_NET=$N/xl.mcn ../e9" --tc 10+0.1 --openings openings-f.txt --skip $((6100 + 20 * i)) --pairs 20 --concurrency 4 --pin "0;1;2;3" --jsonl "../g/games-$1-$i.jsonl" > "../g/$1-$i.log" 2>&1
done; done
