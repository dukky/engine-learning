P=/private/tmp/claude-501/s/808620566713/scratchpad/playouts; R=$P/eng/target/release/rustduck; D=$P/data; S="--a tt=9,cont=0,corr=10"
while ! grep -q ^q1000 $P/run1.log; do sleep 5; done
kid=$(pgrep -P $(cat $P/run1.pid) -x rustduck); kill $(cat $P/run1.pid); kill $kid; sleep 2
q() { n=$1; shift; $R quick "$@" --pos $D/pos.txt --cands $D/c.txt --out $D/$n.txt; echo "$n $(date -u +%H:%M)"; }
q leaf24b games $S --leaf 24000 --rand 2 --child 1000 --temp 10 --games 100
q leaf2b games $S --leaf 2400 --rand 2 --child 1000 --temp 10 --games 300
q q300b games $S --nodes 300 --rand 2 --child 1000 --temp 10 --games 300
for f in 30 40 50 60 70 80 90 100 110 120 130; do q long games --a tt=14,soft=230,tm=7 --nodes 80000 --games 10 --from $f; done
