#!/bin/bash
# orders.sh: several good orders for the walkers' steps, to be timed on the card: three guesses at the costs, six tries each. out/ord-NAME.json, made from out/trace-k and gen/w (prep.sh, `check`)
cd "$(dirname "$0")"; r="nice -n 19 taskset -c ${CPUS:-0-3}"; moves=$(python3 -c "
import json; o=json.load(open('orders/staged.json')); k=o.index('S_op_gives_check'); print(json.dumps(o[k:]))")
python3 stepcosts.py gen/w/rules_staged.h 1 > out/c-len.txt; python3 stepcosts.py gen/w/rules_staged.h 2.5 > out/c-ops.txt; echo > out/c-flat.txt
for v in "len 10" "ops 10" "flat 10" "len 24"; do set -- $v; n=$1$2; seq 0 5 | xargs -P 3 -I{} sh -c "SEED={} $r bin/order2 out/trace-k gen/w/rules_staged.h $([ $1 = flat ] && echo - || echo out/c-$1.txt) 16 out/x-$n-{}.json $2 - W_WALK 2>/dev/null > out/x-$n-{}.txt"
  b=$(for i in 0 1 2 3 4 5; do echo "$(sed 's/.*cycles, \([0-9]*\) cycles a node.*/\1/' out/x-$n-$i.txt) $i"; done | sort -n | head -1 | cut -d' ' -f2); echo "$n: $(cat out/x-$n-$b.txt) (tries: $(sed 's/.*cycles, \([0-9]*\) cycles a node.*/\1/' out/x-$n-?.txt | tr '\n' ' '))"
  python3 -c "import json,sys; json.dump(json.load(open('out/x-$n-$b.json')) + json.loads(sys.argv[1]), open('out/ord-$n.json', 'w'))" "$moves"; done; echo ORDERS-DONE
