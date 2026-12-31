"""One game at a time between two engines on this laptop, both processes alive for the whole match.

`tc_match.py` starts both engines anew for each game. A GPU engine then prepares its programs for each batch size on its
own clock at the start of each game, which says nothing about its play. Here both are started once and warmed up, `ucinewgame`
goes before each game, and before each game a fixed search measures the speed: below --slow times the first figure the match pauses
(a hot, fanless machine), and also while other programs use more than --busy CPUs. Rules and records are those of `tc_match.py`.

usage: local_match.py --a CMD --b CMD --openings FILE --skip N --pairs N --jsonl OUT [--tc 10+0.1 | --nodes N --nodes-b N] [--b-option X=Y]
"""
import argparse, json, os, random, subprocess, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../gumbel-search/match"))
import tc_match
from match import elo, load_openings

ap = argparse.ArgumentParser()
for x in ("--a", "--b", "--openings", "--jsonl"):
    ap.add_argument(x, required=True)
ap.add_argument("--skip", type=int, default=0); ap.add_argument("--pairs", type=int, default=50)
ap.add_argument("--tc", default="10+0.1"); ap.add_argument("--nodes", type=int, default=0); ap.add_argument("--nodes-b", type=int, default=0)
ap.add_argument("--a-option", action="append", default=[]); ap.add_argument("--b-option", action="append", default=[])
ap.add_argument("--warm", type=float, default=15); ap.add_argument("--slow", type=float, default=0.8); ap.add_argument("--busy", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()
Real, alive = tc_match.Uci, {}
PROBE = ["startpos moves e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1e3 e7e5", "startpos moves d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8 f1d3 d7d5 g1f3 c7c5"]


def search(e, pos, ms):
    e.tell("ucinewgame"); e.tell("position " + pos); e.tell("isready"); e.wait("readyok")
    e.nodes, t = 0, time.perf_counter()
    e.tell(f"go movetime {ms}"); e.wait("bestmove")
    return e.nodes / (time.perf_counter() - t)


class Kept(Real):
    """An engine that outlives its games."""
    def close(self):
        if self.hung or self.p.poll() is not None:
            super().close()
            for k in [k for k, e in alive.items() if e is self]:
                del alive[k]


def get(cmd, options=()):
    if (cmd, *options) not in alive:
        e = alive[(cmd, *options)] = Kept(cmd, options)
        t, i = time.time(), 0
        while time.time() - t < args.warm:
            search(e, PROBE[i % 2], 700); i += 1
    return alive[(cmd, *options)]


tc_match.Uci = get
A, B = (args.a, args.a_option), (args.b, args.b_option)


def others():
    """CPUs in use by programs that are not ours (both engines are idle now)."""
    return sum(float(l.split()[0]) for l in subprocess.run(["ps", "-Ao", "pcpu="], capture_output=True, text=True).stdout.splitlines()) / 100


def probe():
    return [round(search(get(*x), PROBE[0], 1000)) for x in (A, B)]


ops = load_openings(args.openings); random.Random(args.seed).shuffle(ops)
base, inc = (float(x) for x in args.tc.split("+"))
first, w, d, l = probe(), 0, 0, 0
print("speed at the start", first, flush=True)
with open(args.jsonl, "a") as log:
    for op in ops[args.skip:args.skip + args.pairs]:
        for white in (True, False):
            for k in range(20):
                time.sleep(1)
                load, now = others(), probe()
                hot = min(n / f for n, f in zip(now, first)) < args.slow
                if not hot and load < args.busy:
                    break
                print(f"pause: speed {now}, other programs {load:.1f} CPUs", flush=True)
                time.sleep(60)
            r = tc_match.play((args.a, args.b, op, white, base, inc, 400, 0.2, args.nodes, args.nodes_b or args.nodes, args.a_option, args.b_option, 1.0))
            r["probe"], r["pauses"] = now, k
            log.write(json.dumps(r) + "\n"); log.flush()
            w += r["res_a"] == 1.0; d += r["res_a"] == 0.5; l += r["res_a"] == 0.0
            n = w + d + l; e, h = elo((w + d / 2) / n, n)
            a = r["nodes"]
            print(f"{n:4d}  A {w}W {d}D {l}L  {(w + d / 2) / n:.3f}  Elo {e:+.0f} +- {h:.0f}  {r['reason']}, {r['plies']} plies, speeds {now}, nodes a move {a['a'] // max(1, a['moves_a'])} {a['b'] // max(1, a['moves_b'])}, left {r['clock_left']}", flush=True)
for e in list(alive.values()):
    Real.close(e)
