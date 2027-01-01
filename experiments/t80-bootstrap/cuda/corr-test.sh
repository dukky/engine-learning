#!/bin/bash
# corr-0101.sh against a trainer that only writes logs; no card
cd "$(dirname "$0")" || exit 1; L=$(mktemp -d); bad=0; mkdir -p "$L/p" "$L/i"; export CORR_CARD=$L/card CORR_LABELS=$L/p CORR_INIT=$L/i CORR_TRAINER=$L/t CORR_N1=6400 CORR_N2=3200 CORR_NV=320 CORR_LEAST=100 CORR_RAM=100 CORR_CPUS=0-1; : > "$L/card"
truncate -s 6400 "$L/p/K186n.bin"; truncate -s 320 "$L/p/K186n-val.bin"; echo x > "$L/i/own-B-long-quiet.bin"; echo x > "$L/i/own-A-quiet.bin"
cat > "$L/t" <<'T'
#!/bin/bash
echo "$*" >> "$CALLS"; while [ $# -gt 0 ]; do case $1 in --out) o=$2;; --hidden) h=$2;; esac; shift; done
sleep "${SLOW:-0}"; [ -n "${CRASH:-}" ] && { echo "out of memory"; exit 3; }
truncate -s $((64 * 768 * h * 2 + 64)) "$o"; echo "epoch 1 lr 1e-6 train 0.0439 val 0.0445 (quantized ${LOSS:-0.0446}) mean|eval| 281 2 pos/s"
T
chmod +x "$L/t"; export CALLS=$L/calls
run() { local d=$1 want=$2; shift 2; mkdir -p "$L/$d"; truncate -s 3200 "$L/$d/K186n-b.bin"; : > "$CALLS"; local o; o=$(flock -o "$L/card" env CORR_BIG="$L/$d" "$@" ./corr-0101.sh | tail -1 | cut -d' ' -f2-); case $o in $want*) echo "ok    $o";; *) echo "WRONG $o (wanted $want)"; bad=1;; esac; }
calls() { [ "$(wc -l < "$CALLS")" = "$1" ] && echo "ok    $1 trainings" || { echo "WRONG $(wc -l < "$CALLS") trainings, wanted $1"; bad=1; }; }
run a "CORR OVER: both nets" X=1; calls 4
grep -c -- "--epoch-size 300 " "$CALLS" | grep -qx 1 && grep -- "--hidden 1024" "$CALLS" | grep -q -- "--epoch-size 200 " && [ "$(grep -c "K186n-b.bin" "$CALLS")" = 2 ] && echo "ok    D sees both files, W one" || { echo "WRONG sizes or files"; bad=1; }
run a "CORR OVER: both nets" X=1; calls 0                  # again: nothing is trained twice
run b "CORR STOPPED: D: loss out of range" LOSS=0.0392; calls 1
run b "CORR OVER: both nets" X=1; calls 4                  # a net with a bad loss was not kept
run c "CORR STOPPED: D: code 3" CRASH=1
run d "CORR STOPPED: D: no time left" CORR_LIMIT=30; calls 0
run e "CORR STOPPED: D: code 124" CORR_LIMIT=63 SLOW=90
run f "CORR STOPPED: a label file" CORR_N1=6401
run g "CORR OVER: dry run" DRY=1; calls 0
run h "CORR STOPPED: D: only" CORR_LEAST=1000
o=$(CORR_BIG=$L/i2 ./corr-0101.sh | tail -1 | cut -d' ' -f2-); case $o in "CORR STOPPED: nobody holds"*) echo "ok    $o";; *) echo "WRONG $o"; bad=1;; esac
mkdir -p "$L/k"; truncate -s 3200 "$L/k/K186n-b.bin"; flock -o "$L/card" env CORR_BIG="$L/k" SLOW=77 ./corr-0101.sh > /dev/null & sleep 3; p=$(pgrep -f "^/bin/bash ./corr-0101.sh" | head -1); [ -n "$p" ] && pgrep -f "sleep 77" > /dev/null && { kill -9 "$p"; sleep 2; pgrep -f "^/bin/bash $L/t" > /dev/null && { echo "WRONG a trainer outlives kill -9"; bad=1; } || echo "ok    after kill -9 no trainer"; } || { echo "WRONG nothing to kill"; bad=1; }
[ $bad = 0 ] && echo "ALL RIGHT" || echo "SOMETHING IS WRONG"; exit $bad
