#!/bin/bash
# The rules of rows-0101.sh against a trainer that only writes logs; no card. Prints the last line of every case.
cd "$(dirname "$0")/.." || exit 1; T=$(mktemp -d -p "${ROWS_TMP:-/mnt/e/mcts-policy-0101}"); export ROWS_TICK=1
cat > "$T/py" <<'P'
#!/bin/bash
# stand-in for python3: losses from $FAKE (step:loss ..), CRASH=step, CHECK=FAIL
while [ $# -gt 0 ]; do case $1 in *check4.py) echo "${CHECK:-PASS}"; [ "${CHECK:-PASS}" = PASS ]; exit;; --out) o=$2; shift;; --steps) s=$2; shift;; --stop) stop=$2; shift;; --h1) h=$2; shift;; esac; shift; done
[ -n "${stop:-}" ] && { echo "card memory: 1 GB"; echo net > "$o"; echo done; exit; }
v=FAKE$h; f=${!v:-$FAKE}; at=0; [ -e "$o.state" ] && at=$(cat "$o.state")
for x in $f; do st=${x%:*}; [ "$st" -gt "$at" ] || continue; [ "$st" -le "$s" ] || continue
  [ "${CRASH:-}" = "$st" ] && { echo "Traceback: out of memory"; exit 1; }
  sleep 1.5; echo "step $st ploss 2.2 400000 pos/s wait 9%"; echo "eval $st {'top1': 0.4, 'top1_20_80': 0.4, 'ploss': ${x#*:}}"; echo net > "$o"; echo "$st" > "$o.state"; done; echo done
P
printf '#!/bin/bash\ncase "$*" in *total*) echo 11264;; *) echo "${USED:-900}";; esac\n' > "$T/smi"; chmod +x "$T/py" "$T/smi"; printf '2048 0\n1024 0\n512 0\n256 0\n' > "$T/speed"; printf '2048 0\n1024 30\n512 0\n256 0\n' > "$T/speed30"; export ROWS_SPEED=$T/speed ROWS_PY=$T/py ROWS_SMI=$T/smi
run() { local d=$1 want=$2; shift 2; got=$(env ROWS_OUT="$T/$d" ROWS_BIG="$T/$d" cuda/rows-0101.sh "$@" | tail -1 | cut -d' ' -f2-); case $got in $want*) echo "ok    $got";; *) echo "WRONG $got (wanted $want)"; esac; }
export FAKE="10000:2.40 30000:2.26 100000:2.17"
run a "ROWS SCREEN PASS WIDTH=2048" screen
run a "ROWS SCREEN PASS WIDTH=2048" screen                                   # again: everything is finished
FAKE1024="30000:2.26 100000:2.14" run b "ROWS SCREEN PASS WIDTH=1024" screen
FAKE1024="30000:2.26 100000:2.164" run b2 "ROWS SCREEN PASS WIDTH=2048" screen  # ahead by less than 10
FAKE="30000:2.27 100000:2.17" run c "ROWS SCREEN FAIL rows-2048: loss 2.27 at step 30000" screen
FAKE="30000:2.26 100000:2.19" run d "ROWS SCREEN FAIL rows-2048: loss 2.19 at step 100000" screen
FAKE="30000:2.26 100000:2.19" run d "ROWS SCREEN FAIL rows-2048: loss 2.19 at step 100000" screen  # again: still a fail
CRASH=30000 run e "ROWS STOPPED: rows-2048: training failed" screen
run e "ROWS SCREEN PASS WIDTH=2048" screen                                   # goes on after the crash
CHECK=FAIL run f "ROWS STOPPED: kernels against the reference" screen
USED=10500 run g "ROWS STOPPED: 10500 MB of the card" screen
run a "ROWS STOPPED: the screen has not named width 512" full 512
FAKE="200000:2.19 800000:2.12" run a "ROWS FULL PASS rows-full-2048" full 2048
cp -r "$T/b" "$T/b3"; FAKE="200000:2.20 800000:2.12" run b3 "ROWS FULL FAIL rows-full-1024: loss 2.20 at step 200000" full 1024
cp -r "$T/b" "$T/b4"; ROWS_SPEED=$T/speed30 FAKE="200000:2.20 800000:2.17" run b4 "ROWS FULL PASS rows-full-1024 loss 2.17, bar 2.1800" full 1024  # a faster width may have more loss
run a "ROWS STOPPED: full needs the width" full 700
(ROWS_OUT="$T/k" ROWS_BIG="$T/k" FAKE="10000:2.4 20000:2.4 30000:2.26 100000:2.1" cuda/rows-0101.sh screen > "$T/k.out" 2>&1 & p=$!; for i in $(seq 60); do sleep 1; grep -q "START rows-2048" "$T/k.out" && break; done; sleep 3; kill $p; wait $p; got=$(tail -1 "$T/k.out" | cut -d' ' -f2-); case $got in "ROWS STOPPED: killed"*) echo "ok    $got";; *) echo "WRONG $got";; esac)
run k "ROWS SCREEN PASS" screen                                              # and goes on
echo "logs in $T"
