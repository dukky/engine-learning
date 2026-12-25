P=/private/tmp/claude-501/s/808620566713/scratchpad/playouts; R=$P/eng/target/release/rustduck; D=$P/data; S="--a tt=9,cont=0,corr=10"
first=0
while [ $first -lt 2900 ] && [ "$(grep ^cand $D/cands.txt 2>/dev/null | cut -d' ' -f2 | sort -u | wc -l)" -lt 300 ]; do
  $R quick cands --pos $D/pos.txt --first $first --n 60 --out $D/cands.txt; first=$((first+60)); done
python3 - <<'Q'
import os
D='/private/tmp/claude-501/s/808620566713/scratchpad/playouts/data/'
by={}
for l in open(D+'cands.txt'):
    w=l.split()
    if w[0]=='cand': by.setdefault(int(w[1]),[]).append(l)
with open(D+'c.txt','w') as f:
    for i in sorted(by)[:300]: f.writelines(by[i])
Q
q() { n=$1; shift; $R quick "$@" --pos $D/pos.txt --cands $D/c.txt --out $D/$n.txt; echo "$n $(date -u +%H:%M)"; }
q q100 games $S --nodes 100 --rand 2 --child 100 --temp 10 --games 1500
q leaf2k games $S --leaf 2400 --rand 4 --child 50 --temp 10 --games 400
q vary2k games $S --leaf 2400 --vary $D/vary.txt --games 400
q long games --a tt=14,soft=230,tm=7 --nodes 80000 --games 10
q x1 search --nodes 2750000
q x2 search --nodes 5500000
q x4 search --nodes 11000000
q vary24k games --a tt=9,cont=0,corr=10 --leaf 24000 --vary $D/vary.txt --games 150
q leaf24k games $S --leaf 24000 --rand 4 --child 50 --temp 10 --games 150
q q300 games $S --nodes 300 --rand 2 --child 100 --temp 10 --games 500
q long games --a tt=14,soft=230,tm=7 --nodes 80000 --games 20 --from 10 --block 10
q own10 search --nodes 27500000 --each 1
q q1000 games $S --nodes 1000 --rand 2 --child 100 --temp 10 --games 80
for f in 30 40 50 60 70 80 90 100 110; do q long games --a tt=14,soft=230,tm=7 --nodes 80000 --games 10 --from $f; done
