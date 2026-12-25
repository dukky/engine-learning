P=/private/tmp/claude-501/s/808620566713/scratchpad/playouts; R=$P/eng2/target/release/rustduck; D=$P/data
while ! grep -q ^q300b $P/run2.log; do sleep 3; done
kid=$(pgrep -P $(cat $P/run2.pid) -x rustduck); kill $(cat $P/run2.pid); kill $kid; sleep 2
m() { n=$1; shift; $R quick match --pos $D/pos.txt --nodes 50000 --wa 0.0015 --wb 0.1 "$@" --out $D/$n.txt; echo "$n $* $(date -u +%H:%M)"; }
m mdouble --double 1 --pairs 300 --from 0
f=0; while [ $(date -u +%H%M) -gt 2000 ] || [ $(date -u +%H%M) -lt 0415 ]; do
  m mquick --qnodes 100 --cut 16 --games 60 --pairs 60 --from $f
  m msmall --qnodes 2400 --cut 1 --games 40 --pairs 60 --from $f
  m mshuf --shuffle 1 --qnodes 100 --cut 16 --games 60 --pairs 30 --from $f
  f=$((f+60)); done
echo "all done"
