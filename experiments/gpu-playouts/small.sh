P=/private/tmp/claude-501/s/808620566713/scratchpad/playouts; R=$P/eng/target/release/rustduck; D=$P/data
for n in 25000 50000 100000 200000 400000 800000; do $R quick search --threads 4 --tt 16 --pos $D/pos.txt --cands $D/c.txt --each 1 --nodes $n --out $D/e$n.txt; done
