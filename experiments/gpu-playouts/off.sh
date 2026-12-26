P=/private/tmp/claude-501/s/808620566713/scratchpad/playouts; R="nice -n 10 $P/eng2/target/release/rustduck"; D=$P/data
$R quick rivals --pos $D/pos.txt --first 700 --n 1200 --nodes 50000 --out $D/riv.txt; echo "rivals $(date -u +%H:%M)"
grep ^cand $D/riv.txt > $D/rc.txt; wc -l $D/rc.txt
$R quick search --pos $D/pos.txt --cands $D/rc.txt --each 1 --nodes 5000000 --tt 18 --out $D/r5m.txt; echo "judge $(date -u +%H:%M)"
