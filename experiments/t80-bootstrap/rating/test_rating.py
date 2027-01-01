#!/usr/bin/env python3
"""Tests of rating.py that need no engine and no game: test_rating.py MAIN (a checkout of dukky/rustduck at the pinned commit).
`test_rating.py MAIN --precision` also prints the interval to expect (400 made-up ratings for each arm)."""
import contextlib, glob, io, json, math, os, random, re, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
T = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import rating

MAIN = os.path.abspath(sys.argv.pop(1)) if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]) else sys.exit(__doc__)
REQUESTS = sorted(glob.glob(T + "/ci-rating*.json"))
FULL = json.load(open(T + "/ci-rating-q73.json"))


def scores(rnd, true, anchor, side):
    """One opening, both colours: `side` is what it is worth to White in Elo; about half of the games between equals are drawn."""
    out = []
    for white in (1, -1):
        p = 1 / (1 + 10 ** ((anchor - true - white * side) / 400))
        d = min(0.5, 1.6 * p, 1.6 * (1 - p))
        u = rnd.random()
        out.append(1.0 if u < p - d / 2 else 0.5 if u < p + d / 2 else 0.0)
    return out


def write_games(where, req, true, rnd):
    """The PGN files the play jobs leave, as fastchess writes them."""
    for j in rating.plan(req, MAIN):
        tag = f"{j['arm']}-{j['name']}-{j['shard']}"
        ops = random.Random(j["seed"])  # the same in both arms
        os.makedirs(f"{where}/games-{tag}")
        with open(f"{where}/games-{tag}/games-{tag}.pgn", "w") as f:
            for n in range(1, j["rounds"] + 1):
                op, side = f"1. {ops.choice('abcdefgh')}4 {{book}} Nf6 {{book}} 2. N{ops.randrange(10**9)} {{book}}", ops.gauss(30, 60)
                for k, s in enumerate(scores(rnd, true[j["arm"]], req["anchors"][j["name"]][0], side)):
                    w, b = (j["arm"], j["name"])[:: 1 if k == 0 else -1]
                    res = "1/2-1/2" if s == 0.5 else "1-0" if (s == 1.0) == (k == 0) else "0-1"
                    f.write(f'[Event "Fastchess Tournament"]\n[Round "{n}"]\n[White "{w}"]\n[Black "{b}"]\n[Result "{res}"]\n[Termination "normal"]\n\n{op} e5 {{0.00/9 1.0s}}\n{res}\n\n')
        json.dump({"factor": 0.8, "model": "made up"}, open(f"{where}/games-{tag}/runner-{tag}.json", "w"))
        json.dump({"peak_mb": 3000, "least_free_mb": 9000}, open(f"{where}/games-{tag}/memory-{tag}.json", "w"))


class Rating(unittest.TestCase):
    def test_requests(self):
        """Every request gives a matrix GitHub takes, with a recipe for every anchor and openings of its own for every anchor and shard."""
        for f in REQUESTS:
            out = subprocess.run([sys.executable, HERE + "/rating.py", "plan", f, MAIN], text=True, capture_output=True, check=True).stdout
            kv = dict(l.split("=", 1) for l in out.splitlines())
            req, jobs = json.load(open(f)), json.loads(kv["matrix"])["include"]
            self.assertEqual(set(kv), {"matrix", "par"})
            self.assertTrue(0 < len(jobs) <= 256 and 0 < int(kv["par"]) <= 20)
            self.assertRegex(req["main"], "^[0-9a-f]{40}$")
            self.assertEqual(len({(j["arm"], j["name"], j["shard"]) for j in jobs}), len(jobs))
            for j in jobs:
                self.assertTrue(j["repo"] and j["ref"] and j["kind"] in ("make", "cargo", "stash"))
                self.assertEqual(len({x["seed"] for x in jobs if (x["name"], x["shard"]) == (j["name"], j["shard"])}), 1)
                self.assertLess(int(j["seed"]), 1 << 63)
            self.assertEqual(len({j["seed"] for j in jobs}), len({(j["name"], j["shard"]) for j in jobs}))
        self.assertEqual(len(rating.plan(FULL, MAIN)), 32)

    def test_ratings_near_the_ladders(self):
        """The ratings typed into the request against the ladder's own, a list or two older: a slip of the pen would show."""
        r = rating.recipes(MAIN)
        for n, (elo, err) in FULL["anchors"].items():
            self.assertLessEqual(abs(elo - r[n]["ccrl"]), 5, n)
            self.assertLessEqual(abs(err - r[n]["ccrl_err"]), 2, n)

    def test_steps_of_the_ladder(self):
        for name in rating.STEPS:
            script, env = rating.ladder_step(MAIN, name)
            subprocess.run(["bash", "-n", "-c", script], check=True)
            for v in ("FASTCHESS_VERSION", "FASTCHESS_SHA256", "BOOK", "BOOKS_SHA", "BOOK_SHA256", "SF10_SHA", "SF10_ARCH"):
                self.assertRegex(env[v], r"^[\w.-]+$")
            # every variable the step reads is given or set by itself
            used = set(re.findall(r"\$\{?([A-Z][A-Z0-9_]+)", script))
            self.assertLessEqual(used, set(env) | {k.upper() for k in rating.RECIPE} | {"NAME"})
        self.assertEqual(env["BOOK"], "8moves_v3.pgn")
        # what the ladder plays with, so that a new pin with other rules is noticed
        text = open(f"{MAIN}/{rating.LADDER}").read()
        for rule in (rating.DRAW, "-resign movecount=3 score=600", "-openings file=\"$BOOK\" format=pgn order=random", "option.Hash=256"):
            self.assertIn(rule, text)

    def test_commands(self):
        self.assertEqual(rating.cores("# CPU,Core\n0,0\n1,0\n2,1\n3,1\n"), ["0", "2"])
        self.assertEqual(rating.cores("0,0\n1,1\n2,0\n3,1\n"), ["0", "1"])
        jobs = {j["arm"]: j for j in rating.plan(FULL, MAIN)}
        prof, match = rating.commands(jobs["mcts-1t"], "main", ["0", "2"])
        self.assertEqual(prof[:3], ["taskset", "-c", "0,2"]); self.assertEqual(match[:3], prof[:3])
        self.assertEqual(match[match.index("-concurrency") + 1], "2"); self.assertEqual(prof[prof.index("--concurrency") + 1], "2")
        prof, match = rating.commands(jobs["mcts-4t"], "main", ["0", "2"])
        self.assertEqual((prof[0], match[0]), ("python3", "engines/fastchess"))
        self.assertEqual(match[match.index("-concurrency") + 1], "1")
        ours, anchor = [i for i, x in enumerate(match) if x == "-engine"]
        self.assertFalse(any("Hash" in x for x in match[ours:anchor])); self.assertIn("option.Hash=256", match[anchor:])
        self.assertEqual(match.count("tc=TC"), 1)

    def test_known_answer(self):
        """Made-up games of engines of 3440 and 3520: the ladder's fit and the difference find them again."""
        true, req = {"mcts-1t": 3440, "mcts-4t": 3520}, {**FULL, "rounds": 250}
        with tempfile.TemporaryDirectory() as d:
            old = os.getcwd(); os.chdir(d)
            try:
                write_games(d + "/games", req, true, random.Random(3))
                r = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import json, rating; sys.exit(rating.report(json.loads(sys.argv[2]), sys.argv[3], 'games'))",
                                    HERE, json.dumps(req), MAIN], text=True, capture_output=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                for arm, elo in true.items():
                    got = json.load(open(f"results-{arm}.json"))
                    self.assertEqual((got["games"], got["pairs"]), (8000, 4000))
                    self.assertLess(abs(got["rating"] - elo), 3.5 * got["sd_games"])
                    self.assertLess(got["sd_games"], 4)
                self.assertRegex(r.stdout, r"mcts-4t over mcts-1t: \+(6|7|8|9)\d ")
                self.assertIn("on 4000 openings", r.stdout)
                self.assertIn("Unusual ends of games: none. Anchors without all 1000 games: none.", r.stdout)
                self.assertIn("least free on a runner: 9000 MB", r.stdout)
            finally:
                os.chdir(old)


def precision(reps=400):
    sys.path.insert(0, MAIN + "/scripts")
    import ccrl_ladder as L
    rnd, n = random.Random(9), FULL["rounds"] * FULL["shards"]
    for true in (3350, 3440, 3520, 3600):
        half, got, inside = 0.0, [], 0
        for _ in range(reps):
            rows = []
            for elo, err in FULL["anchors"].values():
                s = [scores(rnd, true, elo, rnd.gauss(30, 60)) for _ in range(n)]
                flat, penta = sum(s, []), [0] * 5
                for x in s:
                    penta[int(2 * sum(x))] += 1
                rows.append({"anchor": "", "ccrl": elo, "ccrl_err": err, "wins": flat.count(1.0), "draws": flat.count(0.5), "losses": flat.count(0.0),
                             "games": 2 * n, "score": sum(flat) / (2 * n), "penta": penta, "unpaired": [0, 0, 0]})
            r = L.analyse(rows, binomial=False)
            half += (r["ci"][1] - r["ci"][0]) / 2 / reps; got.append(r["rating"]); inside += r["ci"][0] <= true <= r["ci"][1]
        m = sum(got) / reps
        print(f"true {true}, {2 * n * len(FULL['anchors'])} games: mean {m:.1f}, spread {math.sqrt(sum((g - m) ** 2 for g in got) / reps):.1f}, "
              f"half-width {half:.1f} with the anchors' errors, true rating inside {100 * inside / reps:.0f}% (the anchors are exact here)")


if __name__ == "__main__":
    if "--precision" in sys.argv:
        precision()
    else:
        unittest.main(warnings="ignore")
