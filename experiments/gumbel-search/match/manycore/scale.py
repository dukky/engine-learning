#!/usr/bin/env python3
"""scale.py MINUTES [OUT]: how our Monte Carlo engine, Rustduck and Monty gain from more threads on a machine with many cores. Standard library only.
Ends by itself within MINUTES. Each step is skipped if the time left does not hold it. Everything goes to OUT/log.txt and OUT/*.jsonl as it comes, and after
every step a line `STEP name DONE` is printed: whoever watches copies OUT home then. QUICK=1: a trial of a few seconds a step; JACKAL=1: Jackal too (1.2 GB).

CPUs: one hardware thread of each core first, socket after socket, in the order of the L3 caches; the second threads of the cores last. N threads get the first N of that list
(`taskset`): up to 64 on a 2 x 64 machine lie in one socket. Memory is where it is first touched, so the nets lie on the first socket, except in the step
that spreads all pages (`set_mempolicy`), if the container allows it."""
import ctypes, json, os, re, subprocess, sys, threading, time, hashlib, urllib.request, signal
T0 = time.time(); END = T0 + 60 * float(sys.argv[1]) - 45; OUT = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else "out"); HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
os.makedirs(OUT, exist_ok=True); QUICK = os.environ.get("QUICK") == "1"; LOG = open(OUT + "/log.txt", "a", buffering=1); TICK = os.sysconf("SC_CLK_TCK")
def say(*a):
    l = f"{(time.time() - T0) / 60:5.1f} " + " ".join(map(str, a)); print(l, flush=True); LOG.write(l + "\n")
def left(): return END - time.time()
def rec(f, d):
    with open(f"{OUT}/{f}.jsonl", "a") as h: h.write(json.dumps(d) + "\n")
def rd(p, d=""):
    try: return open(p).read().strip()
    except OSError: return d

# ---- the machine
def topology():
    L = []
    for c in sorted(os.sched_getaffinity(0)):
        t = f"/sys/devices/system/cpu/cpu{c}/"; sib = rd(t + "topology/thread_siblings_list", str(c)); first = int(re.split("[,-]", sib)[0])
        L.append((c != first, int(rd(t + "topology/physical_package_id", "0")), rd(t + "cache/index3/shared_cpu_list", "0"), c))
    l3 = {}; [l3.setdefault(x[2], x[3]) for x in sorted(L, key=lambda x: x[3])]
    return sorted((a, s, l3[k], c) for a, s, k, c in L)
TOP = topology(); CPUS = [x[3] for x in TOP]; CORES = sum(not x[0] for x in TOP) or len(TOP); ONE = sum(not x[0] and x[1] == TOP[0][1] for x in TOP) or CORES
def quota():
    q = rd("/sys/fs/cgroup/cpu.max").split(); return float(q[0]) / float(q[1]) if len(q) == 2 and q[0] != "max" else 0
def busy(s=1.5):
    """CPUs at work all over the machine (the host's, where the container shows them), with nothing of ours running."""
    f = lambda: [int(x) for x in rd("/proc/stat").split("\n")[0].split()[1:]]
    a = f(); time.sleep(s); b = f(); d = [y - x for x, y in zip(a, b)]; t = sum(d[:8]) or 1; return (t - d[3] - d[4]) / t * (os.cpu_count() or 1)
say("machine:", *set(re.findall(r"model name\s*: (.*)", rd("/proc/cpuinfo"))), f"| CPUs for us {len(CPUS)}, cores {CORES}, first socket {ONE}, quota {quota() or 'none'}")
say("memory:", " ".join(l for l in rd("/proc/meminfo").split("\n")[:3]), "| limit", rd("/sys/fs/cgroup/memory.max", "?"), "| huge pages", rd("/sys/kernel/mm/transparent_hugepage/enabled", "?"), "| nodes", rd("/sys/devices/system/node/online", "?"))
say("caches:", rd("/sys/devices/system/cpu/cpu0/cache/index3/size", "?"), "for", rd("/sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list", "?"), "| load", rd("/proc/loadavg"), f"| others keep {busy(3):.1f} CPUs busy")
MEM = int(re.search(r"MemAvailable:\s+(\d+)", rd("/proc/meminfo"))[1]) >> 20
lim = rd("/sys/fs/cgroup/memory.max"); MEM = min(MEM, int(lim) >> 30) if lim.isdigit() else MEM

# ---- engines
BASE = dict(x.split("=", 1) for x in open("played-settings.txt").read().split()); BASE.update(MCTS_NET=HERE + "/policy.mcn", MCTS_VNET=HERE + "/vnet.bin", MCTS_PARSTAT="1")
ENG = {"ours": "./ours", "ours-mem": "./ours-mem", "rustduck": "./rustduck", "monty": "./monty", "jackal": "./jackal"}
URL = {"rustduck": ("https://github.com/dukky/rustduck/releases/download/v1.1/rustduck-1.1-linux-avx2", "4869d7925e9cd283b66785dd22e444d43379c5140c19f55c3a29e89dae58872e"),
       "monty": ("https://github.com/official-monty/Monty/releases/download/prerelease-latest/Monty-ubuntu-x86-64-v3-dev-20260512-0950aff1", "8a02f22dd6132c2fc15406ea031dcb2642de500821b6590a4ca4cf90543ec2fb"),
       "jackal": ("https://github.com/TomaszJaworski777/Jackal/releases/download/2.0.0/jackal-2.0.0-x86-64-v3", "2b706718b0f5be7f815182b9bcb73cc6b0295d5e01aaeca7a84d84901cfec106")}
def fetch(n):
    try:
        if not os.path.exists(n): urllib.request.urlretrieve(URL[n][0], n + ".part"); os.rename(n + ".part", n)
        h = hashlib.sha256()
        with open(n, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
        assert h.hexdigest() == URL[n][1], "sum is " + h.hexdigest(); os.chmod(n, 0o755); say(n, "is here, its sum is right")
    except Exception as e: say(f"NO {n}: {type(e).__name__} {e}"); URL[n] = None
GET = {n: threading.Thread(target=fetch, args=(n,), daemon=True) for n in ["rustduck", "monty"] + (["jackal"] if os.environ.get("JACKAL") == "1" else [])}
[t.start() for t in GET.values()]
def have(n):
    if n in GET: GET[n].join(max(1, min(300, left() - 60)))
    return os.path.exists(ENG[n]) and URL.get(n, 1) is not None
LIVE = []
def spread():  # pages on all memory nodes in turn
    n = rd("/sys/devices/system/node/online", "0"); k = 1 + int(re.split("[,-]", n)[-1]); m = ctypes.c_ulong((1 << k) - 1)
    if ctypes.CDLL(None, use_errno=True).syscall(238, 3, ctypes.byref(m), 65) != 0: os.write(2, b"set_mempolicy refused\n"); os._exit(77)
class E:
    def __init__(s, name, threads, cpus, env={}, hash=0, spread_pages=False):
        s.name = name; ours = name.startswith("ours"); s.ours = ours
        e = {**os.environ, **({**BASE, "MCTS_EARLYSTOP": "0", "MCTS_THREADS": str(threads), **env} if ours else {})}
        s.p = subprocess.Popen(["taskset", "-c", ",".join(map(str, cpus)), ENG[name]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=e, preexec_fn=spread if spread_pages else None); LIVE.append(s)
        o = s.ask("uci", "uciok")
        if not ours:
            for k, v in (("Threads", threads), ("Hash", hash or 4096)):
                m = re.search(rf"option name {k} type spin.*max (\d+)", o); v = min(v, int(m[1])) if m else v
                if k == "Threads" and v != threads: say(f"{name} takes {v} threads at most")
                s.put(f"setoption name {k} value {v}")
        s.ask("isready", "readyok")
    def put(s, x): s.p.stdin.write(x + "\n"); s.p.stdin.flush()
    def until(s, w, limit=120):
        t = threading.Timer(limit, s.p.kill); t.start(); o = []
        try:
            for l in s.p.stdout:
                o.append(l)
                if l.startswith(w): return "".join(o)
        finally: t.cancel()
        raise RuntimeError(f"{s.name} gave no {w}: " + "".join(o)[-600:])
    def ask(s, x, w): s.put(x); return s.until(w)
    def cpu(s): f = rd(f"/proc/{s.p.pid}/stat").rsplit(")", 1)[1].split(); return (int(f[11]) + int(f[12])) / TICK
    def rss(s): return int(re.search(r"VmHWM:\s+(\d+)", rd(f"/proc/{s.p.pid}/status"))[1]) >> 10
    def start(s, pos, ms): s.c0, s.t0 = s.cpu(), time.time(); s.put(f"{pos}\ngo movetime {ms}")
    def result(s, ms):
        o = s.until("bestmove", ms / 1000 + 60); r = {"wall": time.time() - s.t0, "cpu": s.cpu() - s.c0, "move": re.findall(r"^bestmove (\S+)", o, re.M)[-1]}
        i = [l for l in o.split("\n") if l.startswith("info ") and " nodes " in l]; g = lambda k: int((re.findall(rf" {k} (-?\d+)", i[-1]) or [0])[-1]) if i else 0
        r.update(nodes=g("nodes"), ms=g("time") or round(1000 * r["wall"]), cp=g("cp"), mate=g("mate"), depth=g("depth"))
        if s.ours:
            w = re.findall(r"^crew: Counts \{(.*?)\} ms ([\d.]+), ([\d.]+) of them before.*?nodes (\d+)(?:; ms to .*?\[(.*?)\])?", o, re.M)[-1]
            r.update({a: int(b) for a, b in re.findall(r"(\w+): (\d+)", w[0])}); r.update(nodes=r["evals"], ms=float(w[1]), before=float(w[2]), tree=int(w[3]), stages=[float(x) for x in w[4].split(",")] if w[4] else [])
        return r
    def close(s):
        if s in LIVE: LIVE.remove(s)
        s.p.kill(); s.p.wait()
def clean(*a):
    for e in list(LIVE): e.close()
signal.signal(signal.SIGTERM, lambda *a: (clean(), os._exit(1)))
GAMES = [[l for l in g.strip().split("\n") if l.startswith("position")] for g in open("positions.txt").read().split("ucinewgame\n") if g.strip()]
MS = 300 if QUICK else 3000; RATE = {}
def cpus(n, at=0): return CPUS[at:at + n]

def speed(name, n, games, tag="", copies=1, where=None, **k):
    """Searches of MS along games (two in each, the tree kept), `copies` engines of `n` threads side by side; the sum of their rates."""
    what = f"{name}{tag}"; es = []
    try:
        b = busy(0.5 if QUICK else 1); es = [None] * copies
        def one(i): es[i] = E(name, n, where or cpus(n, i * n), **k)
        th = [threading.Thread(target=one, args=(i,)) for i in range(copies)]; [t.start() for t in th]; [t.join() for t in th]
        assert all(es), "an engine did not start"
        R = []
        for g in games:
            for e in es: e.put("ucinewgame")
            for e in es: e.ask("isready", "readyok")
            for m in range(2):
                for i, e in enumerate(es): e.start(GAMES[(g + 7 * i) % len(GAMES)][m], MS)
                R += [e.result(MS) for e in es]
        rate = sum(r["nodes"] / r["ms"] for r in R) / (2 * len(games)); mem = sum(e.rss() for e in es)
        RATE.setdefault((what, n, copies), []).append(rate); d = {"what": what, "threads": n, "copies": copies, "games": games, "others": b, "rss": mem, "rows": R}; rec("speed", d)
        one = RATE.get((name, 1, 1)); tot = n * copies; s = f"{what:16s} {n:3d} threads x {copies:3d}: {rate:9.0f} k/s"
        if one: s += f" = {rate / (sum(one) / len(one)):6.1f} times one thread"
        s += f"; CPU us a position {1e3 * sum(r['cpu'] for r in R) / max(1, sum(r['nodes'] for r in R)) * 1e3:6.2f}; CPUs in use {copies * sum(r['cpu'] for r in R) / sum(r['wall'] for r in R):6.1f} of {tot}; memory {mem} MB; others {b:.0f}"
        if name.startswith("ours") and n > 1: s += f"; waiting {100 * sum(r['wait_ns'] for r in R) / 1e6 / sum(r['ms'] * n for r in R):.1f}%, again {100 * sum(r['again'] for r in R) / sum(r['sims'] for r in R):.1f}%, known {100 - 100 * sum(r['values'] for r in R) / sum(r['evals'] for r in R):.0f}%, depth {sum(r['depth'] for r in R) / sum(r['sims'] for r in R):.1f}, ms before {max(r['before'] for r in R):.1f}"
        say(s)
    except Exception as x: say(f"FAILED {what} {n} x {copies}: {type(x).__name__} {str(x)[:500]}")
    finally: [e.close() for e in es if e]
def step(name, need, f, *a, **k):
    if left() < (need / 10 if QUICK else need): say(f"STEP {name} SKIPPED, {left():.0f} s left"); return
    try: f(*a, **k)
    except Exception as x: say(f"FAILED step {name}: {type(x).__name__} {str(x)[:500]}"); clean()
    say(f"STEP {name} DONE, {left():.0f} s left")

ALL = len(CPUS); N = sorted({n for n in (1, 8, 16, 32, 48, 64, 96, 128) if n <= CORES} | {CORES} | ({ALL} if ALL <= 128 else set()))
def first():  # by interest: the machine can be taken away
    o = [n for n in (1, 64, 128, 32, 16, 8, 96, 48) if n in N]; return o + [n for n in N if n not in o]
def curve(name, games, ns, **k):
    for n in ns: speed(name, n, games, **k)
def copies(games):
    for c in [c for c in (64, 128, 32, 8) if c <= CORES and c * 1.3 < MEM] or [CORES]: speed("ours", 1, games, " copies", copies=c)
def extras():
    top = max(n for n in N if n <= CORES); g = [8, 9][:1 if QUICK else 2]
    if ALL > CORES:
        for n in sorted({n for n in (192, 256) if CORES < n <= ALL}): speed("ours", n, g)
    if ONE < CORES and top >= 64: speed("ours", 64, g, " 2 sockets", where=CPUS[:32] + CPUS[ONE:ONE + 32]); speed("ours", top, g, " spread pages", spread_pages=True)
    speed("ours", top, g, " batch 64", env={"MCTS_TBATCH": "64"}); speed("ours-mem", top, g)
    speed("ours", 8, g, " copies of 8", copies=top // 8) if top >= 16 else None
    if have("rustduck") and ALL > CORES: speed("rustduck", min(ALL, 256), g)

def quality():
    """Every engine and number of threads on the same 60 positions at 1 s a move, groups side by side on cores of their own; judged at home by long searches."""
    P = [g[1] for g in GAMES][:4 if QUICK else 60]; half = ONE if ONE < CORES else CORES // 2; groups = []
    for e in ("ours", "rustduck"):
        if have(e): groups.append([x for x in ((e, min(64, half), 0), (e, min(32, half // 2), half), (e, min(16, half // 4), half + half // 2)) if x[1] >= 1])
    for e in ("ours", "rustduck"):
        if have(e): groups.append([(e, CORES, 0)])
    for g in groups:
        if left() < len(P) * 1.15 + 20: say("no time for", g); continue
        es = [E(e, n, cpus(n, at), hash=8192 if MEM > 60 else 512) for e, n, at in g]
        for i, p in enumerate(P):
            for x in es: x.put("ucinewgame")
            for x in es: x.ask("isready", "readyok")
            for x in es: x.start(p, 1000)
            for x, (e, n, at) in zip(es, g): rec("quality", {"engine": e, "threads": n, "pos": i, **x.result(1000)})
        [x.close() for x in es]; say("quality:", [(e, n) for e, n, _ in g], "done")
def games():
    """Ours against Rustduck and against Monty, a game each at a time on half of the cores, as many threads for both as the half has cores; until the time is over."""
    half = ONE if ONE < CORES else CORES // 2; B = [cpus(half, 0), cpus(half, half)]; secs = int(left() - 15); ps = []; H = 4096 if MEM > 60 else 64
    env = " ".join(f"{k}={v}" for k, v in BASE.items() if k != "MCTS_PARSTAT")
    for i, (o, opt) in enumerate((("rustduck", [f"Hash={H}", f"Threads={half}", "Move Overhead=1"]), ("monty", [f"Hash={H}", f"Threads={half}"]))):
        if not have(o): continue
        cmd = [sys.executable, "tc_match.py", "--a", f"env {env} MCTS_THREADS={half} {HERE}/ours", "--b", f"{HERE}/{o}", "--tc", "1+0.05" if QUICK else "10+0.1", "--openings", "openings.txt", "--pairs", "60", "--skip", str(60 * i), "--concurrency", "1",
               "--pin", ",".join(map(str, B[i])), "--jsonl", f"{OUT}/games-{o}.jsonl"] + [x for a in opt for x in ("--b-option", a)]
        ps.append((o, subprocess.Popen(cmd, stdout=open(f"{OUT}/games-{o}.txt", "w"), stderr=subprocess.STDOUT, start_new_session=True)))
    say(f"games 10+0.1, {half} threads against {half}, for {secs} s:", [o for o, _ in ps]); e = time.time() + (30 if QUICK else secs)
    while time.time() < e and any(p.poll() is None for _, p in ps): time.sleep(5)
    for o, p in ps:
        if p.poll() is None: os.killpg(p.pid, signal.SIGKILL); p.wait()
        say(f"ours against {o}:", (rd(f"{OUT}/games-{o}.txt").split("\n") or [""])[-1][:300])

e = 1 if QUICK else 2
step("ours, first half", 30, curve, "ours", [0, 1][:e], first())
step("copies", 60, copies, [2])
if have("rustduck"): step("rustduck", 60, curve, "rustduck", [0, 1][:e], [n for n in first() if n in (1, 8, 32, 64, 128, CORES)], hash=16384 if MEM > 40 else 1024)
if have("monty"): step("monty", 60, curve, "monty", [0, 1][:e], [n for n in first() if n in (1, 8, 32, 64, 128, CORES)], hash=16384 if MEM > 40 else 1024)
step("quality", 90, quality)
step("ours, second half", 150, curve, "ours", [4, 5][:e], first()[::-1])
step("extras", 150, extras)
if "jackal" in GET and have("jackal"): step("jackal", 60, curve, "jackal", [0, 1][:e], [n for n in first() if n in (1, 8, 32, 64, 128, CORES)], hash=16384 if MEM > 40 else 1024)
step("games", 90, games)
clean(); say("ALL DONE")
