"""One turn on the card of questions 120 to 126: plays the next unfinished steps for at most 20 minutes, one game at a time, both engines alive and warmed up.

Started by session.sh through turn.sh; the folders come from env.sh. Exit: 0 more to play, 10 all played, 11 others want the card or STOP exists, 12 others keep the CPU busy, 13 an arm stopped for faults.
A pair of games is written when both are played, so a half pair is dropped and a finished one counts once. `chunk.py status` prints the scores; `chunk.py smoke` plays 2 short games of the two CPU engines and needs no card.
"""
import glob, json, math, os, random, subprocess, sys, time

L, C, G, HERE = (os.environ[k] for k in "L C G HERE".split())
M = HERE + "/../../gumbel-search/match"
sys.path.insert(0, M)
import tc_match
from match import load_openings
from pairs import elo, stats

LIMIT, T0, GAP = 1170, time.time(), 0.05  # seconds: of a turn; between two moves, for threads that are still busy after their move
NETS = ["791556", "744204"]
OPS = load_openings(HERE + "/../../t80-bootstrap/openings-leela.txt")
BLOCK = {"q120r": (280, 20), "q120m": (280, 20), "q121": (240, 20), "q122": (0, 200), "q123": (0, 200), "q124": (0, 100), "q125r": (200, 24), "q125m": (200, 24)}
COUNTS = {"r": [100_000, 400_000, 1_600_000], "m": [16_000, 64_000, 256_000]}  # question 126, against 1,000 nodes of Lc0
for side, counts in COUNTS.items():
    for n in counts:
        BLOCK[f"q126{side}-{n}"] = (320, 40)
# (arm, pairs to have before the next line starts), by value
PLAN = [("speed-cpu", 1), ("speed-card", 1), ("q120r", 20), ("q120m", 20), ("q121", 20), ("q122", 100), ("q123", 100), ("q125r", 12), ("q125m", 12),
        ("q122", 200), ("q123", 200), ("q125r", 24), ("q125m", 24), ("q124", 100)] + [(a, 40) for a in BLOCK if a.startswith("q126")]


def records(arm):
    p = f"{L}/games/games-{arm}-0.jsonl"
    return [json.loads(l) for l in open(p) if l.endswith("\n")] if os.path.exists(p) else []


def score(arm):
    """Mean and standard error by pairs, of side A."""
    by = {}
    for r in records(arm):
        by.setdefault(r["start"], []).append(r["res_a"])
    return stats([sum(v) / 2 for v in by.values()])


def saved(name):
    p = f"{L}/games/{name}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def save(name, x):
    p = f"{L}/games/{name}.json"
    json.dump(x, open(p + ".tmp", "w"), indent=1); os.rename(p + ".tmp", p)


# ---- the engines and the rules of the register that choose between settings
def rustduck(t):
    return pinned(t) + f"{L}/bin/rustduck", (f"Threads={t}", "Hash=1024", "Move Overhead=10")


def ours(t):
    return pinned(t) + f"env MCTS_NET={L}/bin/policy.mcn MCTS_VNET={L}/bin/own-K186.bin {open(L + '/bin/played-settings.txt').read().strip()} MCTS_THREADS={t} {L}/bin/mcts", ()


def lc0(net, threads=2, batch=None, more=()):
    o = () if batch is None else (f"Threads={threads}", f"MinibatchSize={batch}")
    return f"{C}/b-cuda/lc0 --weights={C}/nets/{net}.pb.gz", o + ("MoveOverheadMs=50",) + tuple(more)


def pinned(t, force=None):
    """6 threads are tied to one thread of each core if that is more than 5% faster (for the slower of the two engines' gains)."""
    s = saved("speed-cpu")
    tie = force if force is not None else bool(s) and min(s[e]["6 tied"] / s[e]["6"] for e in "rm") > 1.05
    return "taskset -c 0,2,4,6,8,10 " if t == 6 and tie else ""


def threads():
    """Question 120: the number with the higher mean of the two scores; 12 if level."""
    return 12 if (score("q120r")[0] + score("q120m")[0]) / 2 >= 0.5 else 6


def setup(net):
    """Question 121: the smallest batch with at least 0.8 of the best speed in searches of 0.3 s."""
    s = saved("speed-card")[net]
    best = max(v[0] for k, v in s.items() if k.isdigit())
    return min(int(k) for k, v in s.items() if k.isdigit() and v[0] >= 0.8 * best)


def fast_net():
    return NETS[0] if score("q121")[0] >= 0.5 else NETS[1]


def sides(arm):
    """Commands of A and B, clock, nodes of A and B."""
    if arm in ("q120r", "q120m"):
        e = rustduck if arm == "q120r" else ours
        return e(12), e(6), "10+0.1", 0, 0
    if arm == "q121":
        return lc0(NETS[0], batch=setup(NETS[0])), lc0(NETS[1], batch=setup(NETS[1])), "10+0.1", 0, 0
    a = (rustduck if arm in ("q122", "q124", "q125r") or arm.startswith("q126r") else ours)(threads())
    if arm == "q124":
        return a, ours(threads()), "10+0.1", 0, 0
    if arm.startswith("q126"):
        return a, lc0(NETS[0], batch=setup(NETS[0]), more=("SmartPruningFactor=0",)), "10+0.1", int(arm.split("-")[1]), 1000
    net = NETS[0] if arm.startswith("q125") else fast_net()
    return a, lc0(net, batch=setup(net)), "60+0.6" if arm.startswith("q125") else "10+0.1", 0, 0


# ---- engines that live as long as the turn
Real = tc_match.Uci


class Kept(Real):
    def tell(self, line):
        if line.startswith("position "):
            time.sleep(GAP)
        super().tell(line)

    def close(self):
        if self.hung or self.p.poll() is not None:
            super().close()
            for k in [k for k, e in alive.items() if e is self]:
                del alive[k]


alive = {}
WARM = ["startpos moves e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1e3 e7e5", "startpos moves d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8 f1d3 d7d5 g1f3 c7c5"]


def search(e, pos, ms):
    """Nodes a second of a fresh search."""
    e.tell("ucinewgame"); e.tell("position " + pos); e.tell("isready"); e.wait("readyok")
    e.nodes, t = 0, time.perf_counter()
    e.tell(f"go movetime {ms}")
    if e.wait("bestmove") is None:
        raise RuntimeError("no answer")
    return e.nodes / (time.perf_counter() - t)


def get(cmd, options=()):
    k = (cmd, tuple(options))
    if k not in alive:
        alive[k] = Kept(cmd, options)
        t, i = time.time(), 0
        while time.time() - t < (12 if "/lc0 " in cmd else 2):
            search(alive[k], WARM[i % 2], 500); i += 1
    return alive[k]


def quit_all(keep=()):
    for k in [k for k in alive if k not in keep]:
        Real.close(alive.pop(k))


tc_match.Uci = get


# ---- who else is there
def busy():
    f = [int(x) for x in open("/proc/stat").readline().split()[1:]]
    return (f[0] + f[1] + f[2] + f[5] + f[6]) / os.sysconf("SC_CLK_TCK")


def wanted():
    """Does anybody but the turn.sh that started this hold or wait for the lock, is a trainer on the card, or is there a stop file?"""
    if os.path.exists(L + "/STOP"):
        return "STOP"
    mine, p = set(), os.getpid()
    while p > 1:
        mine.add(p); p = int(open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[1])
    for f in glob.glob("/proc/[0-9]*/fd/9"):
        try:
            if int(f.split("/")[2]) not in mine and os.readlink(f) == G + "/card.lock":
                return "the lock"
        except OSError:
            pass
    for p in subprocess.run(["pgrep", "nnue-trainer"], capture_output=True, text=True).stdout.split():
        try:
            if "libcuda" in open(f"/proc/{p}/maps").read():
                return "a trainer"
        except OSError:
            pass


def leave(code, why=""):
    quit_all()
    print(time.strftime("%FT%TZ", time.gmtime()), "turn ends", code, why, flush=True)
    sys.exit(code)


def polite():
    w = wanted()
    if w:
        leave(11, w)


# ---- the steps
def positions(n):
    p = [l.strip()[9:] for l in open(M + "/speed/positions.txt") if l.startswith("position")]
    random.Random(120).shuffle(p)
    return p[:n]


def after_move(e):
    """CPUs still in use in the 50 ms after a move and in the 500 ms after those (this process and others do next to nothing meanwhile)."""
    a, b = [], []
    for i in range(16):
        e.tell("position " + WARM[i % 2]); e.tell("go movetime 250"); e.wait("bestmove")
        x = busy(); time.sleep(0.05); y = busy(); time.sleep(0.5); z = busy()
        a.append((y - x) / 0.05); b.append((z - y) / 0.5)
    return round(sum(a) / len(a), 2), round(sum(b) / len(b), 2)


def speed(what):
    out, P = {}, positions(8)
    if what == "speed-cpu":
        for turn in range(2):
            for e, f in (("r", rustduck), ("m", ours)):
                for name, t, tie in (("6", 6, False), ("6 tied", 6, True), ("12", 12, False)):
                    polite()
                    cmd, o = f(t)
                    cmd = pinned(t, tie) + cmd.removeprefix("taskset -c 0,2,4,6,8,10 ")
                    x = get(cmd, o)
                    v = [search(x, p, 1000) for p in P]
                    out.setdefault(e, {})[name] = out.get(e, {}).get(name, 0) + sum(v) / len(v) / 2
                    if turn:
                        out[e][name + " after its move"] = after_move(x)
                    quit_all()
    else:
        for net in NETS:
            out[net] = {}
            for name, t, b in [(str(b), 2, b) for b in (16, 32, 64, 128, 256)] + [("defaults", 2, None), ("1 thread, 32", 1, 32)]:
                polite()
                x = get(*lc0(net, t, b))
                out[net][name] = [round(sum(search(x, p, ms) for p in P) / len(P)) for ms in (300, 1500)]
                if name in ("32", "128"):
                    out[net][name + " after its move"] = after_move(x)
                quit_all()
                print(net, name, out[net][name], flush=True)
    save(what, out); print(json.dumps(out), flush=True)


def play(arm, goal):
    a, b, tc, na, nb = sides(arm)
    first, n = BLOCK[arm]
    path = f"{L}/games/games-{arm}-0.jsonl"
    done = {r["start"] for r in records(arm)}
    base, inc = (float(x) for x in tc.split("+"))
    worst = 4 * (base + 100 * inc) if not na else 90
    quit_all((a, b))
    for op in OPS[first:first + n]:
        if len(done) >= goal:
            return
        if op[0] in done:
            continue
        pair = []
        for white in (True, False):
            polite()
            if time.time() - T0 + worst * (1 - len(pair) / 2) > LIMIT:
                leave(0)
            for x in (a, b):
                get(*x)
            for k in range(6):
                x = busy(); time.sleep(1); o = busy() - x
                if o < 1.5:
                    break
                if k == 5:
                    leave(12, f"others use {o:.1f} CPUs")
                polite(); time.sleep(20)
            x, t = busy(), time.time()
            r = tc_match.play((a[0], b[0], op, white, base, inc, 400, 0.2, na, nb, a[1], b[1], 1.0))
            s = time.time() - t
            r.update(arm=arm, a=a, b=b, tc=tc, others_before=round(o, 2), others_during=round((busy() - x - r["use"]["a"]["cpu"] - r["use"]["b"]["cpu"]) / s, 2), at=int(t), seconds=round(s))
            pair.append(r)
        with open(path, "a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in pair)); f.flush(); os.fsync(f.fileno())
        done.add(op[0]); m, se = score(arm)
        print(f"{time.strftime('%FT%TZ', time.gmtime())} {arm} {len(done)}/{goal} {m:.3f} +- {1.96 * se:.3f}  nodes a move {[round(r['nodes'][k] / max(1, r['nodes']['moves_' + k])) for r in pair for k in 'ab']}, others {[r['others_during'] for r in pair]}, {[r['reason'] for r in pair]}", flush=True)
        if faulty(arm):
            leave(0, f"{arm} stopped: faults")


def faulty(arm):
    """More than 2 games and more than 5% lost by time, a crash or an illegal move: the arm stops, the others go on."""
    r = records(arm)
    f = sum(x["reason"].split()[0] in ("time", "illegal", "hung", "crashed") for x in r)
    return f > 2 and f > 0.05 * len(r)


def status():
    for arm in BLOCK:
        r = records(arm)
        if not r:
            continue
        m, se = score(arm)
        use = {k: sorted(x["use"][k]["nps"] for x in r)[len(r) // 2] for k in "ab"}
        cpu = {k: round(sum(x["use"][k]["cpu"] for x in r) / sum(x["use"][k]["s"] for x in r), 2) for k in "ab"}
        mv = {k: round(sum(x["nodes"][k] for x in r) / sum(x["nodes"]["moves_" + k] for x in r)) for k in "ab"}
        ms = {k: round(1000 * sum(x["use"][k]["s"] for x in r) / sum(x["nodes"]["moves_" + k] for x in r)) for k in "ab"}
        res = [x["res_a"] for x in r]
        print(f"{arm}: {len(r) // 2} pairs, +{res.count(1)} ={res.count(.5)} -{res.count(0)}, {m:.4f} [{m - 1.96 * se:.4f}, {m + 1.96 * se:.4f}], Elo {elo(m):+.0f} [{elo(m - 1.96 * se):+.0f}, {elo(m + 1.96 * se):+.0f}]; nodes a move {mv}, a second (as reported, median of games) {use}, ms a move {ms}, CPUs {cpu}, "
              f"MB {max(x['use']['a']['mb'] for x in r)} {max(x['use']['b']['mb'] for x in r)}; faults {sum(x['reason'].split()[0] in ('time', 'illegal', 'hung', 'crashed') for x in r)}, games with others over 1 CPU {sum(x['others_during'] > 1 for x in r)}{' STOPPED' if faulty(arm) else ''}")
    if records("q120r") and records("q120m"):
        print("threads:", threads())
    for n in ("speed-cpu", "speed-card"):
        print(n, json.dumps(saved(n)))


def smoke():
    """No card, no lock: both CPU engines at 2+0.02, one pair."""
    for w in (True, False):
        a, b = rustduck(6), ours(6)
        r = tc_match.play((a[0], b[0], OPS[400], w, 2, 0.02, 400, 0.2, 0, 0, a[1], b[1], 1.0))
        print(r["reason"], r["res_a"], r["plies"], r["use"], r["nodes"], flush=True)
    quit_all()


def main():
    if subprocess.run(["sha256sum", "-c", "--quiet", "pins.sha"], cwd=L).returncode:
        leave(1, "a pinned file has changed")
    os.makedirs(L + "/games", exist_ok=True)
    for arm, goal in PLAN:
        if arm.startswith("speed"):
            if not saved(arm):
                polite()
                # the card's test takes about 9 minutes, that of the CPU engines about 4: each at the start of a turn, or what is left of one
                if time.time() - T0 > 500:
                    leave(0)
                speed(arm)
        elif not faulty(arm) and len(records(arm)) // 2 < goal:
            play(arm, goal)
    leave(13 if any(faulty(a) for a in BLOCK) else 10)


if len(sys.argv) > 1:
    {"status": status, "smoke": smoke}[sys.argv[1]]()
else:
    main()
