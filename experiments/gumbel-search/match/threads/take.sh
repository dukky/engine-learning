#!/bin/bash
# take.sh LOG COMMAND...: hold every job lock of the shared desktop, check that the machine is
# quiet, run COMMAND, and note every 30 s what else used a cpu. Exits 75 without running
# COMMAND if something else is active. COMMAND does not inherit the locks; when this
# script is told to stop (or ends in any way it can trap) it ends COMMAND first, then
# the locks go.
A=${LOCKS:-$HOME/agent-runs}; LOG=$1; shift
i=20
for l in nets-gpu.lock cpuslots/0 cpuslots/1 cpuslots/2 cpuslots/3 speed/slot8.lock speed/slot10.lock; do
  eval "exec $i>$A/$l"
  flock -w "${WAIT_S:-3600}" $i || { echo "$(date -u +%T) $l is still held: not run"; exit 75; }
  echo "$(date -u +%T) holds $l"; i=$((i + 1))
done
end() { # the command and all it started, before the locks go: TERM, 10 s, KILL
  [ -n "$C" ] || return
  kill -TERM -- -$C 2>/dev/null
  for i in $(seq 50); do kill -0 -- -$C 2>/dev/null || return; sleep 0.2; done
  kill -KILL -- -$C 2>/dev/null
  while kill -0 -- -$C 2>/dev/null; do sleep 0.2; done
}
trap 'end; kill $W 2>/dev/null; echo "$(date -u +%T) released"' EXIT
trap 'exit 130' INT TERM HUP
# processes above 2% of one cpu over 10 s that are not ours: "cpu% pid command"
others() {
  python3 - "$$" "$1" <<'P'
import os, sys, time
me, secs = sys.argv[1], float(sys.argv[2])
def snap():
    r = {}
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            s = open(f"/proc/{p}/stat").read(); f = s[s.rindex(")") + 2:].split()
            r[p] = (f[1], int(f[11]) + int(f[12]), s[s.index("(") + 1:s.rindex(")")])
        except OSError:
            pass
    return r
a = snap(); time.sleep(secs); b = snap()
def ours(p):
    while p in b and p not in ("0", "1"):
        if p == me:
            return True
        p = b[p][0]
    return False
for p, (_, t, c) in b.items():
    u = (t - (a[p][1] if p in a else 0)) / secs  # ticks of 10 ms: per cent of a cpu
    if u > 2 and not ours(p):
        print(f"{u:.0f}% {p} {c}")
P
}
systemctl --user is-active --quiet ob-worker && { echo "the OpenBench worker is active: not run"; exit 75; }
for try in 1 2 3 4 5 6; do o=$(others 10); [ -z "$o" ] && break; sleep 20; done
[ -z "$o" ] || { echo "not quiet, not run: $o"; exit 75; }
echo "$(date -u +%T) quiet, load $(cut -d' ' -f1-3 /proc/loadavg)"
(while :; do o=$(others 10 | tr '\n' ';'); echo "$(date -u +%FT%T) load $(cut -d' ' -f1 /proc/loadavg) others: ${o:-none}"; sleep 20; done >> "$LOG") 20>&- 21>&- 22>&- 23>&- 24>&- 25>&- 26>&- &
W=$!
# its own process group, so that all of it can be ended; the wait can be interrupted
FORCE=1 setsid "$@" 20>&- 21>&- 22>&- 23>&- 24>&- 25>&- 26>&- &
C=$!
wait $C; R=$?
C=
exit $R
