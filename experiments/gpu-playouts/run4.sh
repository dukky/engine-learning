P=/private/tmp/claude-501/s/808620566713/scratchpad/playouts; R=$P/eng2/target/release/rustduck; D=$P/data
f=1000; while [ $(date -u +%H%M) -lt 0410 ]; do
  $R quick match --pos $D/pos.txt --nodes 50000 --wa 0.0015 --wb 0.025 --within 10 --qnodes 100 --cut 16 --games 60 --pairs 60 --from $f --out $D/mlight.txt; echo "mlight $f $(date -u +%H:%M)"
  f=$((f+60)); done
echo "all done"
