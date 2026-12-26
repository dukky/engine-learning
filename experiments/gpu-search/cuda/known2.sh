#!/bin/bash
# Test 2 of the tuner (cuda/KNOWN2.md) in one turn on the card: exactness, loss, gate, tune, back. It draws no verdict. Needs card.lock held (cuda/turn.sh),
# cuda/known2.conf with the start set, the environment of known.sh, MODE=clock. A stage that fails ends it; nothing is tried again with other settings.
cd "$(dirname "$0")/.."; mkdir -p "$OUT"; S=$OUT/known2.txt; export MODE=${MODE:-clock} CONF=cuda/known2.conf HELD=1 TURN=1 DUMPED=100000  # every game is kept
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$S"; }
grep -q 'RATE=4;' cuda/known2.conf && grep -q '^START=' cuda/known2.conf && ! grep -q '^START="21 2240 1040 5798 ' cuda/known2.conf || { say "no start set chosen yet, or another rate: not starting"; exit 1; }
keep() {  # GAMES_DIR: where all agents' games are collected, with a line each in INDEX.txt
  [ -d "$GAMES_DIR" ] || return 0; local f n
  for f in "$OUT"/loss-$MODE.dump "$OUT"/tune-$MODE.*.dump "$OUT"/back-$MODE.dump; do [ -s "$f" ] || continue; n=$(date -u +%F)-gamemem-known2-$(basename "$f"); [ -e "$GAMES_DIR/$n" ] && continue
    ln -s "$f" "$GAMES_DIR/$n"; echo "$n | about 25000, node clock 1000000:10000 | 444 KB player | the tune program's draw rule and win rule at 1200 | $(basename "$f" | cut -d- -f1) of the known-answer test 2 | gpu-game-memory $(cat COMMIT)" >> "$GAMES_DIR/INDEX.txt"; done
}
trap keep EXIT
stage() { bash cuda/known.sh $1 > "$OUT/stage-$1.out" 2>&1; local c=$?; say "$MODE $1: code $c"; [ $c = 0 ] || { say "STOPPED at $1"; exit 1; }; }
stage check; stage loss
# the match is worse (A) against today (B): "MATCH A scores ..., Elo -x (95% low to high)"
hi=$(grep "^MATCH" "$OUT/known-$MODE.txt" | tail -1 | sed -n 's/.*(95% \([-+0-9.]*\) to \([-+0-9.]*\)).*/\2/p')
[ -n "$hi" ] || { say "no figure for the loss"; exit 1; }
awk -v h="$hi" 'BEGIN {exit !(h < -15)}' || { say "GATE: the loss's interval ends at $hi, not wholly above 15: no tune, no verdict"; say "TEST2 DONE"; exit 0; }
say "GATE passed: the interval ends at $hi"
stage tune; stage back; say "TEST2 DONE"
