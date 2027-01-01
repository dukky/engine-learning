#!/bin/bash
# The rules of rows-0101.sh against a trainer that only writes logs; no card. Prints the last line of every case.
cd "$(dirname "$0")/.." || exit 1; T=$(mktemp -d -p "${ROWS_TMP:-/mnt/e/mcts-policy-0101}"); L=$(mktemp -d); export ROWS_TICK=1 ROWS_CARD=$L/card.lock; : > "$ROWS_CARD"
cat > "$L/py" <<'P'
#!/bin/bash
# stand-in for python3: losses from $FAKE (step:loss ..), CRASH=step, CHECK=FAIL, SLOWCHECK=seconds
while [ $# -gt 0 ]; do case $1 in *check4.py) for i in $(seq "${SLOWCHECK:-0}"); do sleep 1; done; echo "${CHECK:-PASS}"; [ "${CHECK:-PASS}" = PASS ]; exit;; --out) o=$2; shift;; --steps) s=$2; shift;; --stop) stop=$2; shift;; --h1) h=$2; shift;; esac; shift; done
[ -n "${stop:-}" ] && { echo "card memory: 1 GB"; echo net > "$o"; echo done; exit; }
v=FAKE$h; f=${!v:-$FAKE}; at=0; [ -e "$o.state" ] && at=$(cat "$o.state"); c=CRASH$h; c=${!c:-${CRASH:-}}
for x in $f; do st=${x%:*}; [ "$st" -gt "$at" ] || continue; [ "$st" -le "$s" ] || continue
  [ "$c" = "$st" ] && { echo "Traceback: out of memory"; exit 1; }
  sleep 1.5; echo "step $st ploss 2.2 400000 pos/s wait 9%"; echo "eval $st {'top1': 0.4, 'top1_20_80': 0.4, 'ploss': ${x#*:}}"; echo net > "$o"; echo "$st" > "$o.state"; done; echo done
P
printf '#!/bin/bash\ncase "$*" in *total*) echo 11264;; *) echo "${USED:-900}";; esac\n' > "$L/smi"; chmod +x "$L/py" "$L/smi"; export ROWS_PY=$L/py ROWS_SMI=$L/smi
bad=0; judge() { case $1 in $2*) echo "ok    $1";; *) echo "WRONG $1 (wanted $2)"; bad=1; esac; }
held() { flock -o "$ROWS_CARD" "$@"; }  # as turn.sh: the lock is held while the script runs, and the script does not inherit it
run() { local d=$1 want=$2; shift 2; judge "$(held env ROWS_OUT="$L/$d" ROWS_BIG="$T/$d" cuda/rows-0101.sh "$@" | tail -1 | cut -d' ' -f2-)" "$want"; }
start() { local d=$1; shift; setsid flock -o "$ROWS_CARD" env ROWS_OUT="$L/$d" ROWS_BIG="$T/$d" cuda/rows-0101.sh "$@" > "$L/$d.out" 2>&1 & for i in $(seq 90); do sleep 1; grep -q "$until" "$L/$d.out" 2>/dev/null && break; done; sleep 2; pid=$(pgrep -f "^/bin/bash cuda/rows-0101.sh" | head -1); [ -n "$pid" ] && [ "$(trainers)" -ge 1 ] || { echo "WRONG $d: nothing runs that could be stopped"; bad=1; }; }
trainers() { pgrep -fc "^/bin/bash $L/py"; }
export FAKE="10000:2.40 30000:2.26 100000:2.17"
run a "ROWS SCREEN PASS 2048 units: loss 2.17, bar 2.181 (information only; 1024 units: 2.17, speed worth 12 Elo; 512 units: 2.17" screen
run a "ROWS SCREEN PASS 2048 units" screen                                   # again: everything is finished
FAKE1024="30000:2.26 100000:2.14" run b "ROWS SCREEN PASS 2048 units: loss 2.17" screen  # a better narrow net changes nothing
CRASH1024=30000 run b2 "ROWS SCREEN PASS 2048 units: loss 2.17, bar 2.181 (information only; 512" screen  # nor does one that fails
ROWS_LATE=0 run b3 "ROWS SCREEN PASS 2048 units: loss 2.17, bar 2.181 (information only)" screen
FAKE="30000:2.27 100000:2.17" run c "ROWS SCREEN FAIL rows-2048: loss 2.27 at step 30000" screen
FAKE="30000:2.26 100000:2.19" run d "ROWS SCREEN FAIL rows-2048: loss 2.19 at step 100000" screen
FAKE="30000:2.26 100000:2.19" run d "ROWS SCREEN FAIL rows-2048: loss 2.19 at step 100000" screen  # again: still a fail
run d "ROWS STOPPED: the screen has not passed" full
CRASH=30000 run e "ROWS STOPPED: rows-2048: code 1: Traceback" screen
run e "ROWS SCREEN PASS" screen                                              # goes on after the crash
CHECK=FAIL run f "ROWS STOPPED: kernels against the reference" screen
USED=10500 run g "ROWS STOPPED: 10500 MB of the card" screen
FAKE="200000:2.19 800000:2.12" run a "ROWS FULL PASS rows-full-2048 loss 2.12, bar 2.120" full
cp -r "$L/b" "$L/b4"; mkdir "$T/b4"; FAKE="200000:2.20 800000:2.11" run b4 "ROWS FULL FAIL rows-full-2048: loss 2.20 at step 200000" full
cp -r "$L/b" "$L/b5"; mkdir "$T/b5"; FAKE="200000:2.19 800000:2.125" run b5 "ROWS FULL FAIL rows-full-2048: loss 2.125 at step 800000" full
FAKE="200000:2.20 800000:2.14" run a "ROWS FULL PASS rows-full-1024 loss 2.14, bar 2.145" full 1024
cp -r "$L/b" "$L/b6"; mkdir "$T/b6"; FAKE="200000:2.20 800000:2.15" run b6 "ROWS FULL FAIL rows-full-1024: loss 2.15 at step 800000, 2.145 or less" full 1024
judge "$(held cuda/rows-0101.sh full 512 | tail -1)" "usage: "
judge "$(ROWS_OUT=$L/n ROWS_BIG=$T/n cuda/rows-0101.sh screen | tail -1 | cut -d' ' -f2-)" "ROWS STOPPED: nobody holds"  # without a turn
# signals: TERM while it trains and while it checks, KILL, and a turn that dies
long="10000:2.4 20000:2.4 30000:2.26 40000:2.3 50000:2.3 60000:2.3 70000:2.3 80000:2.3 100000:2.1"
until="START rows-2048" FAKE=$long start k screen; kill "$pid"; sleep 4; judge "$(tail -1 "$L/k.out" | cut -d' ' -f2-), $(trainers) trainers left" "ROWS STOPPED: killed; the same command goes on, 0 trainers left"
run k "ROWS SCREEN PASS" screen                                              # and goes on
until="CHECK 1 1" SLOWCHECK=300 start l screen; kill "$pid"; sleep 5; judge "$(tail -1 "$L/l.out" | cut -d' ' -f2-), $(trainers) checks left" "ROWS STOPPED: killed; the same command goes on, 0 checks left"
until="START rows-2048" FAKE=$long start m screen; kill -9 "$pid"; sleep 2; judge "after kill -9: $(trainers) trainers left" "after kill -9: 0 trainers left"
run m "ROWS SCREEN PASS" screen
until="START rows-2048" FAKE=$long start o screen; kill -9 "$(pgrep -f "^flock -o $ROWS_CARD" | head -1)"; sleep 6; judge "$(tail -1 "$L/o.out" | cut -d' ' -f2-), $(trainers) trainers left" "ROWS STOPPED: rows-2048: nobody holds"
[ $bad = 0 ] && echo "ALL RIGHT; logs in $L" || echo "SOMETHING IS WRONG; logs in $L"
