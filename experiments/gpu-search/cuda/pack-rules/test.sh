#!/bin/bash
# cuda/pack-rules/test.sh: run.sh without a card. Stub programs answer, hang, fail or are cut off; every case has to end as it should, in time and with nothing left running.
set -u; here=$(cd "$(dirname "$0")" && pwd); t=$(mktemp -d); trap 'rm -rf "$t"' EXIT; bad=0
new() { rm -rf $t/p; mkdir -p $t/p/{bin,lib,data,smi}; cp $here/run.sh $t/p/; echo stub > $t/p/VERSION
cat > $t/p/smi/nvidia-smi <<'S'
#!/bin/bash
case "$*" in *power.draw*) while :; do echo "400, 2500, 20000"; sleep 0.5; done;; *memory.used*) cat "$USED";; *name*) echo "Stub card";; *) echo 31000;; esac
S
cat > $t/p/bin/hk <<'S'
#!/bin/bash
p=$(basename $0); [ $# = 1 ] && exit 0; echo "$p $*" >> calls; parts=; while [ $# -gt 0 ]; do case $1 in --parts) parts=$2;; --ref) ref=1;; --seconds) s=$2;; --tune) s=10;; esac; shift; done
echo "bytes a lane: 600000 (x)"; echo "warps: 2720, with 128 registers"
if [ -n "${ref:-}" ]; then case " $HANG " in *" ${p%w} "*) case $p in *w) echo "STUCK: launch 3 has not ended after 5.0 s"; echo "  op_gen 40 warp 7.1 game 5,"; exit 4;; esac; trap '' TERM; sleep 100;; esac
  case " $WRONG " in *" $p "*) echo "IDENTICAL 1999 of 2000 searches"; exit 1;; esac; echo "IDENTICAL 2000 of 2000 searches (x)"; exit 0; fi
sleep $((s / 5)); [ "$parts" = auto ] && parts=72:21; case $p in *t) echo "exact 100.5 M nodes/s, x" >&2;; c*) echo "RESULT a mnps=96.0 plies_s=1";; *) echo "RESULT a mnps=100.0 plies_s=1";; esac; echo "SPLIT net ${parts%:*}, moves ${parts#*:}, walkers 77 of 170 processors"
S
chmod +x $t/p/smi/* $t/p/bin/hk; for x in hs ht ck cs ct hkw hsw htw ckw csw ctw; do cp $t/p/bin/hk $t/p/bin/$x; done; echo 300 > $t/used; }
run() { ( cd $t/p; export USED=$t/used; env PATH=$t/p/smi:$PATH HANG="${HANG:-}" WRONG="${WRONG:-}" "$@" bash run.sh > all.txt 2>&1 ); }
want() { if grep -qE "$2" $t/p/all.txt; then echo "ok   $1"; else echo "WRONG $1: no '$2'"; tail -5 $t/p/all.txt; bad=1; fi; }
gone() { sleep 0.5; pgrep -f "$t/p" > /dev/null && { echo "WRONG $1: something still runs"; pgrep -fa "$t/p"; bad=1; } || echo "ok   $1: nothing left running"; }
new; run A=1; want "all well: summary" "^k: c 96.00 \(2\), h 100.00 \(2\), c is 96.0% of h"; want "all well: 1,000 nodes" "^s-1000-nodes: c 96"; want "all well: end" "^== END"; gone "all well"
new; HANG=ck run LIMIT=2; want "one hangs: said" "NOT EXACT: ck is not timed"; want "one hangs: where" "op_gen 40 warp 7.1 game 5"; want "one hangs: the others go on" "^t: c .* h "; grep -q "round. ck\|round [12] ck" $t/p/all.txt && { echo "WRONG: timed"; bad=1; }; gone "one hangs"
new; WRONG=hs run A=1; want "one wrong" "NOT EXACT: hs"; want "one wrong: no ratio" "^s: c 96.00 \(2\), h 0.00 \(0\)$"
new; (sleep 4; touch $t/p/STOP) & b=$SECONDS; HANG=ck run LIMIT=30; want "STOP in a hanging program" "STOPPED by the file STOP"; [ $((SECONDS - b)) -le 7 ] && echo "ok   STOP: gone after $((SECONDS - b)) s" || { echo "WRONG STOP took $((SECONDS - b)) s"; bad=1; }; gone STOP
new; b=$SECONDS; run TOTAL=12; want "hard stop" "TIME IS OVER|no time left"; [ $((SECONDS - b)) -le 15 ] && echo "ok   hard stop: $((SECONDS - b)) s" || { echo "WRONG hard stop took $((SECONDS - b))"; bad=1; }; gone "hard stop"
new; b=$SECONDS; HANG=ck run TOTAL=5 LIMIT=30; want "hard stop in a hanging program" "TIME IS OVER"; [ $((SECONDS - b)) -le 7 ] || { echo "WRONG: took $((SECONDS - b)) s"; bad=1; }; gone "hard stop in a hanging program"
new; echo 9000 > $t/used; run A=1; want "a trainer on the card" "ANOTHER PROGRAM IS ON THE CARD"; [ -e $t/p/calls ] && grep -q ref $t/p/calls && { echo "WRONG: started"; bad=1; }
[ $bad = 0 ] && echo "ALL CASES AS THEY SHOULD" || { echo "SOMETHING IS WRONG"; exit 1; }
