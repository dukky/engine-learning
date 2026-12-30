"""Tests: the model, the plan after lost and doubled jobs, a whole tune by toy engines. usage: python3 test_tune.py"""
import io, json, math, os, random, sys, tempfile, contextlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import tune
from model import NO_PRIOR, SLOPE, Fit, box, env, features, load_settings, point, value, values

S = load_settings()
D = len(S)


def quiet(f, *a):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        f(*a)
    return out.getvalue()


def stops(f, *a):
    try:
        quiet(f, *a)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("it should have stopped")


def test_settings():
    x = [0.5, -1, 2, 0.3, -0.7, 1, 1, -1]
    assert all(abs(a - b) < 1e-3 for a, b in zip(point(S, values(S, x)), x))
    assert all(lo < -0.9 and hi > 0.9 for lo, hi in box(S)), "a limit nearer than a step"
    e = dict(w.split("=") for w in env(S, [0.0] * D).split())
    assert (e["MCTS_CPUCT"], e["MCTS_PTEMP"], e["MCTS_RPTEMP"]) == ("1.8000", "1.2000", "1.2000")  # the root's is a multiple
    assert dict(w.split("=") for w in env(S, [0, 0, 0, 0, 1, 1, 0, 0]).split())["MCTS_RPTEMP"] == f"{1.2 * 1.17 * 1.3:.4f}"
    assert value(S[0], 99) == S[0]["hi"]


def test_fit():
    """Exact scores of a known quadratic: the fit finds it, whatever the prior says."""
    r = random.Random(3)
    want = [r.uniform(-3, 3) for _ in range(D)] + [-r.uniform(4, 8) if i == j else r.uniform(-1, 1) for i in range(D) for j in range(i, D)]
    f = Fit(D)
    for _ in range(3000):
        x, z = tune.draw_pair(r, [0.0] * D, box(S))
        f.add(x, z, 0.5 + SLOPE * sum(c * (p - q) for c, p, q in zip(want, features(x), features(z))) + r.choice((-1e-3, 1e-3)))
    f.done()
    assert max(abs(a - b) for a, b in zip(f.c, want)) < 0.5, max(abs(a - b) for a, b in zip(f.c, want))
    x = f.best(box(S))
    for i in range(D):  # a maximum: no step to a side is better
        for h in (-0.05, 0.05):
            y = x[:]
            y[i] = min(max(y[i] + h, box(S)[i][0]), box(S)[i][1])
            assert f.gain(y)[0] <= f.gain(x)[0] + 1e-9


def test_error():
    """The stated error of a slope is the one that repeats show."""
    r, got = random.Random(5), []
    for _ in range(60):
        f = Fit(2, {"b": (0, 1e3), "square": (0, 1e3), "cross": (0, 1e3)})
        for _ in range(300):
            f.add([r.choice((-1, 1)), r.choice((-1, 0, 1))], [r.choice((-1, 1)), r.choice((-1, 0, 1))], 0.5 + r.gauss(0, 0.15))
        f.done()
        got.append((f.c[0], f.error(0), f.noise))
    real = math.sqrt(sum(g[0] ** 2 for g in got) / 60)
    assert 0.75 < real / (sum(g[1] for g in got) / 60) < 1.3
    assert abs(sum(g[2] for g in got) / 60 - 0.15) < 0.01


def test_plan():
    """Lost, half written and doubled files; the numbers that are missing are made up for by the next batch."""
    req = {"tag": "t", "batches": 3, "pairs": 200, "shards": 4, "at_once": 2}
    with tempfile.TemporaryDirectory() as d:
        parts = tune.plan(req, 1, d)
        assert len(parts) == 4 and parts[0]["centre"] == values(S, [0.0] * D)
        numbers = [i for p in parts for lo, hi in p["todo"] for i in range(lo, hi)]
        assert numbers == list(range(200))
        assert "no pairs" in stops(tune.plan, req, 2, d)
        r = random.Random(1)

        def write(name, part, keep=1.0, bad=False, tag="t", build="b"):
            with open(os.path.join(d, name), "w") as f:
                for lo, hi in part["todo"]:
                    for i in range(lo, lo + int((hi - lo) * keep)):
                        x, z = tune.draw_pair(r, point(S, part["centre"]), box(S))
                        f.write(json.dumps({"tag": tag, "commit": "c", "build": build, "i": i, "batch": part["batch"], "centre": part["centre"], "x": values(S, x), "z": values(S, z),
                                            "score": [0.5, 1.0 if x[2] > z[2] else 0.0], "why": [], "bad": ["time"] * bad, "evals": [1, 1], "s": [1, 1], "plies": [1, 1]}) + "\n")
                f.write('{"tag": "t", "i": 1')  # cut off

        write("a.jsonl", parts[0]); write("a-again.jsonl", parts[0]); write("b.jsonl", parts[1], 0.5); write("c.jsonl", parts[2]); write("other.jsonl", parts[3], tag="u")
        two = tune.plan(req, 2, d)
        numbers = [i for p in two for lo, hi in p["todo"] for i in range(lo, hi)]
        assert numbers == list(range(75, 100)) + list(range(150, 400)), numbers
        assert two[0]["centre"]["fpu"] > parts[0]["centre"]["fpu"]  # the setting that won
        assert abs(point(S, two[0]["centre"])[2]) <= 1.001
        for p in two:
            write(f"two-{p['shard']}.jsonl", p)
        assert tune.plan(req, 2, d) == []  # done: a restart plays nothing twice
        assert "MCTS_FPU" in quiet(tune.report, req, d)
        rest = tune.plan(req, 9, d)  # after the last batch: all that is missing
        assert [i for p in rest for lo, hi in p["todo"] for i in range(lo, hi)] == list(range(400, 600))
        assert "No candidate yet" in quiet(tune.report, req, d)
        for p in rest:
            write(f"three-{p['shard']}.jsonl", p)
        assert "This is the candidate" in quiet(tune.report, req, d) and tune.plan(req, 9, d) == []
        write("three-0.jsonl", rest[0], build="other")
        assert "different builds" in stops(tune.plan, req, 9, d)
        for p in rest:
            os.remove(os.path.join(d, f"three-{p['shard']}.jsonl"))
        write("bad.jsonl", {"batch": 3, "centre": two[0]["centre"], "todo": [[400, 420]]}, bad=True)
        assert "look into it" in stops(tune.plan, req, 3, d)


def test_steps():
    """The rule for the steps on made-up games of the size of the steps run: a step that costs 45 is cut, one that costs 6 is left."""
    r, cut = random.Random(9), {45.0: 0, 6.0: 0}
    runs, told = 12, []
    for _ in range(runs):
        true = [45.0] + [6.0] * (D - 1)
        f = Fit(D, NO_PRIOR)
        for _ in range(3200):
            x, z = tune.draw_pair(r, [0.0] * D, box(S))
            elo = sum(k * (b * b - a * a) for k, a, b in zip(true, x, z))
            f.add(x, z, 1 / (1 + 10 ** (-elo / 400)) + r.gauss(0, 0.2))
        f.done()
        k = D
        for i in range(D):
            cut[true[i]] += tune.new_step(S[i], -f.c[k]) != S[i]["step"]
            told += [(true[i], -f.c[k], f.error(k))]
            k += D - i
    print("  a true loss of", "; ".join(f"{t:.0f}: told {sum(b for a, b, _ in told if a == t) / n:.1f} on average, error {sum(c for a, _, c in told if a == t) / n:.1f}, step cut in {cut[t]} of {n}"
                                        for t, n in ((45.0, runs), (6.0, runs * (D - 1)))))
    assert cut[45.0] == runs and cut[6.0] <= 1
    assert tune.new_step(S[0], 45) == round(1.25 ** 0.7, 3) and tune.new_step(S[1], 45) == 0.21 and tune.new_step(S[1], 6) == 0.3


TOY = '''import os, random, sys
import chess
# plays at random, and the more so the further its MCTS_FPU is from 0.4: with the chance of that it gives nothing, else it takes the best piece
off = min(abs(float(os.environ["MCTS_FPU"]) - 0.4) * 4, 1)
b, r = chess.Board(), random.Random()
for line in sys.stdin:
    w = line.split()
    if w[0] == "uci": print("uciok")
    elif w[0] == "isready": print("readyok")
    elif w[0] == "quit": break
    elif w[0] == "position":
        k = w.index("moves") if "moves" in w else len(w)
        b = chess.Board(" ".join(w[2:k]))
        for m in w[k + 1:]: b.push_uci(m)
    elif w[0] == "go":
        take = lambda m: (b.piece_type_at(m.to_square) or 0) if r.random() > off else 0
        m = max(b.legal_moves, key=lambda m: take(m) + r.random() / 2)
        print(f"info depth 1 nodes 10 nps 10\\nbestmove {m.uci()}")
    sys.stdout.flush()
'''


def test_whole():
    """Two batches of real games between toy engines, of which only MCTS_FPU matters (best at 0.4): it goes up from 0.3."""
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "toy.py"), "w").write(TOY)
        req = {"tag": "toy", "batches": 2, "pairs": 60, "shards": 2, "at_once": 4, "nodes": 10}
        for batch in (1, 2):
            for p in tune.plan(req, batch, d):
                quiet(tune.play_part, req, p, os.path.join(d, f"{batch}-{p['shard']}.jsonl"), f"env {{}} {sys.executable} {d}/toy.py")
        got = tune.read(d, "toy")
        assert sorted(got) == list(range(120)) and not tune.faults(got.values())
        assert all(len(r["score"]) == 2 and r["evals"] == [10, 10] for r in got.values())
        x = tune.centre_after(S, list(got.values()))
        assert x[2] > 0.1, x
        tune.play_part({**req, "minutes": 0}, {"batch": 3, "shard": 0, "centre": got[0]["centre"], "todo": [[200, 300]]}, os.path.join(d, "late.jsonl"), "false")
        assert not open(os.path.join(d, "late.jsonl")).read()  # out of time: it ends in order


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
