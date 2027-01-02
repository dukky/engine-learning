#!/usr/bin/env python3
"""manycore.py MACHINE MINUTES bid|on-demand DOLLARS: rents one machine with many cores, runs pack.tgz (run.sh) on it, copies its results home every 20 s, destroys it.
MINUTES: the whole life of the machine; DOLLARS: what it may cost at worst, traffic included. Made from scripts/vast_cpu/cpurent.py; runs where that runs (the desktop).
Started by nobody but the one whom the owner has given the money."""
import os, signal, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, os.path.expanduser("~/agent-runs/trial5080/code"))
import trial as T
HERE = Path(__file__).resolve().parent; MID, MIN, TYP, MAX = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], float(sys.argv[4]); BID = TYP == "bid"; assert TYP in ("bid", "on-demand") and MAX <= 0.30
api = T.Api(T.KEY.read_text().strip()); say = T.say
o = [x for x in api.call("POST", "/v0/bundles/", {"limit": 200, "allocated_storage": 20, "rentable": {"eq": True}, "machine_id": {"eq": MID}, "type": TYP}).get("offers") or []]
if not o: sys.exit("no such offer")
o = max(o, key=lambda x: x["cpu_cores_effective"]); price = round(float(o["min_bid"]) * 1.15, 3) if BID else float(o["dph_total"]); o["bid"] = price
worst = price * MIN / 60 + 3 * float(o.get("inet_down_cost") or 0) + 0.1 * float(o.get("inet_up_cost") or 0)
say(f"{o['cpu_name']} {o['cpu_cores_effective']:.0f} threads, {o['cpu_ram']} MB, {TYP} ${price:.3f}/h, at worst ${worst:.2f}")
if worst > MAX: sys.exit("too dear")
f = HERE / time.strftime("run-%m%d-%H%M%S"); f.mkdir(); sh = T.Ssh(f); label = f"cpu-trial-many-{int(time.time())}"; t0 = time.time(); end = t0 + 60 * MIN
lim = T.Limits(label="cpu-trial-", disk=20, bid=BID); mid = None; dog = T.start_watchdog(label, end + 60, T.KEY)
def home():
    """What there is so far, over what was copied before."""
    try:
        r = subprocess.run(sh.cmd(sh.at, "cd /root/pack && tar cz out run.log 2> /dev/null"), stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
        if r.stdout: subprocess.run(["tar", "xzf", "-", "-C", str(f)], input=r.stdout, capture_output=True, timeout=30)
    except subprocess.TimeoutExpired: pass
    p = f / "run.log"; return p.read_text(errors="replace") if p.exists() else ""
T.set_signals()
try:
    mid = T.rent(api, o, label, sh.pubkey, end, lim); say(f"machine {mid}")
    T.Machine(api, sh, mid, end, f, {}).wait_up(600); say("in")
    with open(HERE / "pack.tgz", "rb") as p: r = subprocess.run(sh.cmd(sh.at, "mkdir -p /root/pack && tar xzf - -C /root/pack"), stdin=p, capture_output=True, timeout=600)
    if r.returncode: raise T.Stop("the package did not arrive: " + r.stderr.decode()[-300:])
    m = int((end - time.time()) / 60 - 1.5); say(f"package is there; {m} minutes for run.sh"); seen = 0
    if m < 5: raise T.Stop("too little time left")
    sh.run(f"cd /root/pack; (nohup setsid bash run.sh {m} > run.log 2>&1 < /dev/null; echo END >> run.log) > /dev/null 2>&1 &", 30)
    while time.time() < end - 40:
        time.sleep(20); x = home(); print(x[seen:], end="", flush=True); seen = len(x)
        if x.rstrip().endswith("END"): break
        if api.instance(mid) is None: say("INTERRUPTED: the machine is gone"); break
except (T.Stop, T.ApiError, T.Interrupted, Exception) as e: say(f"PROBLEM: {type(e).__name__} {str(e)[:300]}")
finally:
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP): signal.signal(s, signal.SIG_IGN)
    if sh.at: home()
    ids = {mid} if mid else set()
    try: ids |= {int(i["id"]) for i in api.labelled(label)}
    except Exception as e: say(str(e))
    ok = all([api.destroy(i) for i in ids])
    if ok: dog.terminate()
    say(f"machine destroyed: {ok}, {(time.time() - t0) / 60:.0f} minutes, about ${price * (time.time() - t0) / 3600:.2f} + traffic; credit {api.credit()}; results in {f}"); say("MANYCORE END")
