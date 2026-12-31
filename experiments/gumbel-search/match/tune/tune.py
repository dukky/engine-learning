"""Many settings of the engine tuned together by pairs of games: DESIGN.md. The games are the only state.

Every pair of games is a line of a file: its number, the settings of both sides, the results. What to play next follows from
the lines there are, so any job may fail, stop early or run twice: the next batch plays the numbers that are missing.

usage: tune.py plan REQUEST BATCH DIR            what batch 1, 2, .. has to play (for GitHub: shards=.. to $GITHUB_OUTPUT)
       tune.py play REQUEST PART OUT ENGINE      play one part of it; ENGINE: the command, with {} for the settings
       tune.py check ENGINE                      does each setting reach the engine?
       tune.py fit REQUEST DIR                   the table, the best point and the request for the acceptance match
REQUEST (requests/*.json): {"tag", "batches", "pairs" a batch, "shards", "at_once" games a job, "pin", "tc" or "nodes", "minutes" a job}
"""
import glob, hashlib, json, math, os, random, subprocess, sys, time
from multiprocessing import Pool, Queue

from model import NO_PRIOR, PRIOR, Fit, box, env, load_settings, point, value, values

HERE = os.path.dirname(os.path.abspath(__file__))
OPENINGS = os.path.join(HERE, "../../../t80-bootstrap/openings-{}.txt")
WIDTH = 1.0  # steps from the centre
BAD = ("time", "illegal", "hung", "crashed")
TOO_LARGE, SMALLER = 25.0, 0.7  # a step that costs more Elo than this in the steps run is cut to this part, in steps' own scale
# what the games depend on, beside the settings of the engine's command and the time a move gets
PLAYED = ("gumbel-search/src gumbel-search/orders gumbel-search/Cargo.toml gumbel-search/Cargo.lock gumbel-search/pgo.sh gumbel-search/match/match.py "
          "gumbel-search/match/tc_match.py chesscore chesscore-nnue own-net own-net-512 t80-bootstrap/ci-build.sh").split()


def draw_pair(r, centre, limits, width=WIDTH):
    """The settings of the two sides. Half of the pairs stand on opposite sides of the centre, a step away in every
    setting: they say most about the slopes. The others are drawn alone, 0 or a step: they say where the top is."""
    put = lambda step: [min(max(c + width * s, lo), hi) for c, s, (lo, hi) in zip(centre, step, limits)]
    if r.random() < 0.5:
        s = [r.choice((-1, 1)) for _ in centre]
        return put(s), put([-a for a in s])
    return put([r.choice((-1, 0, 1)) for _ in centre]), put([r.choice((-1, 0, 1)) for _ in centre])


def next_centre(fit, centre, limits):
    """The best point of the fit, at most a step from the last centre in each setting."""
    return fit.best([(max(lo, c - 1), min(hi, c + 1)) for (lo, hi), c in zip(limits, centre)])


def build(req, engine):
    """The commit, and a sum over what the games depend on: that must be one for all pairs of a tune. (Not the commit itself:
    the request that goes on after a stop, or with other steps, is a commit too.)"""
    git = lambda *a: subprocess.run(["git", *a], cwd=os.path.join(HERE, "../../.."), capture_output=True, text=True, check=True).stdout
    mode = [w for w in sorted(engine.split()) if w.startswith("MCTS_") and "/" not in w] + [str(req.get("nodes", 0)), req.get("tc", "10+0.1")]
    return git("rev-parse", "HEAD").strip()[:10], hashlib.sha1((git("ls-tree", "HEAD", *PLAYED) + " ".join(mode)).encode()).hexdigest()[:10]


def read(where, tag):
    """The pairs in the files below a directory, each number once. Stops if they were not all played by the same build in the same way."""
    got = {}
    for f in sorted(glob.glob(os.path.join(where, "**", "*.jsonl"), recursive=True)):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:  # the job was cut off while it wrote
                continue
            if r["tag"] == tag:
                got.setdefault(r["i"], r)
    kinds = {r["build"]: r["commit"] for r in got.values()}
    if len(kinds) > 1:
        sys.exit(f"games of different builds, first commits {', '.join(sorted(kinds.values()))}: take a new tag, or leave those runs out of `resume`")
    return got


def fitted(settings, pairs, prior=PRIOR):
    """The fit to all pairs without a fault. The records hold values, so the steps in settings.json may change in between."""
    fit = Fit(len(settings), prior)
    for r in pairs:
        if not r["bad"]:
            fit.add(point(settings, r["x"]), point(settings, r["z"]), sum(r["score"]) / 2)
    return fit.done()


def centre_after(settings, pairs):
    """The centre of the next batch: the best point, at most a step in each setting from the middle of the last batch's points."""
    if not pairs:
        return [0.0] * len(settings)
    last = max(r["batch"] for r in pairs)
    centre = next(r["centre"] for r in pairs if r["batch"] == last)
    return next_centre(fitted(settings, pairs), point(settings, centre), box(settings))


def missing(req, got, batch):
    """Numbers up to the end of a batch that have no games; none if they are too few to matter."""
    todo = [i for i in range(min(batch, req["batches"]) * req["pairs"]) if i not in got]
    return todo if len(todo) >= 0.02 * req["pairs"] else []


def faults(pairs):
    return sum(bool(r["bad"]) for r in pairs)


def ranges(numbers):
    out = []
    for i in numbers:
        if out and i == out[-1][1]:
            out[-1][1] += 1
        else:
            out.append([i, i + 1])
    return out


def plan(req, batch, where):
    """The parts of a batch: what is missing of all numbers up to its end, at the centre that the pairs so far give.
    (A batch after the last one makes up for what is missing.)"""
    settings, got = load_settings(), read(where, req["tag"])
    if batch > 1 and not got:
        sys.exit("no pairs from the earlier batches: something is broken")
    if faults(got.values()) > 5 + 0.01 * len(got):
        sys.exit(f"{faults(got.values())} of {len(got)} pairs with a time loss, crash or illegal move: look into it first")
    todo = missing(req, got, batch)
    if not todo:
        return []
    centre = values(settings, centre_after(settings, list(got.values())))
    n = min(req["shards"], math.ceil(len(todo) / 20))
    return [{"batch": batch, "shard": k, "centre": centre, "todo": ranges(todo[len(todo) * k // n: len(todo) * (k + 1) // n])} for k in range(n)]


def openings():
    """All sets but the openings of the acceptance match and those that ratings and other engines are measured on; shuffled."""
    from match import load_openings
    key = lambda op: " ".join(op[0].split()[1:5])
    seen = {key(op) for op in load_openings(os.path.join(HERE, "accept-openings.txt"))}
    out = []
    for name, kept in (("b", range(1600, 1650)), ("c", ()), ("d", ()), ("e", ()), ("f", range(5360, 5760))):
        ops = load_openings(OPENINGS.format(name))
        random.Random(1).shuffle(ops)  # the order of tc_match.py, in which MATCHES.md counts
        out += [op for i, op in enumerate(ops) if i not in kept and key(op) not in seen]
    random.Random(2).shuffle(out)
    return out


def play_pair(job):
    from tc_match import play
    i, req, engine, op, settings, x, z = job
    a, b = (engine.replace("{}", env(settings, p)) for p in (x, z))
    base, inc = (float(v) for v in req.get("tc", "10+0.1").split("+"))
    g = [play((a, b, op, white, base, inc, 400, 0.2, req.get("nodes", 0), req.get("nodes", 0), [], [], 1.0)) for white in (True, False)]
    per_move = lambda k: round(sum(r["nodes"][k] for r in g) / max(1, sum(r["nodes"]["moves_" + k] for r in g)))
    return i, {"score": [r["res_a"] for r in g], "why": [r["reason"] for r in g], "bad": [r["reason"] for r in g if r["reason"].split()[0] in BAD],
               "evals": [per_move("a"), per_move("b")], "s": [round(sum(r["ms"]) / 1000, 1) for r in g], "plies": [r["plies"] for r in g]}


def play_part(req, part, out, engine):
    from tc_match import pin
    settings, limits, ops = load_settings(), box(load_settings()), openings()
    centre, (commit, made) = point(settings, part["centre"]), build(req, engine)
    end = time.time() + 60 * req.get("minutes", 300)

    def jobs():
        for lo, hi in part["todo"]:
            for i in range(lo, hi):
                x, z = draw_pair(random.Random(f"{req['tag']}-{part['batch']}-{i}"), centre, limits)
                yield i, req, engine, ops[i % len(ops)], settings, x, z

    cpus = None
    if req.get("pin"):
        cpus = Queue()
        for s in req["pin"].split(";"):
            cpus.put({int(c) for c in s.split(",")})
    n = req["at_once"]
    with open(out, "a") as f, Pool(n, pin, (cpus,)) as pool:
        todo, running, drawn = jobs(), [], {}
        while True:
            while len(running) < n and time.time() < end:  # (not `imap`: it would draw all jobs at once, past the end of the time)
                job = next(todo, None)
                if job is None:
                    break
                drawn[job[0]] = job[5:]
                running.append(pool.apply_async(play_pair, (job,)))
            if not running:
                break
            done = [r for r in running if r.ready()]
            running = [r for r in running if not r.ready()]
            for r in done:
                i, rec = r.get()
                x, z = drawn.pop(i)
                rec = {"tag": req["tag"], "commit": commit, "build": made, "i": i, "batch": part["batch"], "centre": part["centre"], "x": values(settings, x), "z": values(settings, z), **rec}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"pair {i}: {rec['score']} {rec['why']} {rec['evals']} positions a move, {rec['s']} s", flush=True)
            time.sleep(0.05)


def check(engine):
    """A search with every setting at its default, written out, is the search without them; with one a step away it is not."""
    settings = load_settings()

    def moves(e):
        go = "position startpos\ngo nodes 4000\nposition fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1\ngo nodes 8000\n"
        r = subprocess.run(engine.replace("{}", e), shell=True, input="uci\nisready\n" + go + "quit\n", capture_output=True, text=True, timeout=300)
        got = [" ".join(w for k, w in enumerate(l.split()) if l.split()[k - 1] not in ("time", "nps")) for l in r.stdout.splitlines() if l.startswith(("info depth", "bestmove"))]
        if r.returncode or len(got) < 4:
            sys.exit(f"the engine failed with {e!r}: {r.stderr[-500:]}")
        return got

    zero = [0.0] * len(settings)
    plain = moves("")
    if moves(env(settings, zero)) != plain:
        sys.exit(f"the starting values are not the engine's defaults: {env(settings, zero)}")
    for k, s in enumerate(settings):
        if moves(env(settings, [float(j == k) for j in range(len(settings))])) == plain:
            sys.exit(f"{s['env']} changes nothing")
    print(f"all {len(settings)} settings reach the engine; the starting values are its defaults")


def report(req, where):
    settings, got = load_settings(), read(where, req["tag"])
    pairs = list(got.values())
    if not pairs:
        sys.exit("no pairs")
    fit, alone, d = fitted(settings, pairs), fitted(settings, pairs, NO_PRIOR), len(settings)
    x = centre_after(settings, pairs)
    steps_run = "nodes" in req  # which sets the steps and nothing else
    n, mean = len(pairs), lambda k: sum(r["evals"][k] for r in pairs) / len(pairs)
    print(f"### {req['tag']}: {n} pairs ({2 * n} games) of {req['batches'] * req['pairs']}, {faults(pairs)} left out for a fault; {sum(sum(r['s']) for r in pairs) / n / 2:.1f} s a game, "
          f"{(mean(0) + mean(1)) / 2:.0f} positions a move; noise of a pair {fit.noise:.3f}\n")
    print("| setting | default | step | slope at the default, Elo a step | loss a step away, by the data alone | best together |" + " step for the tune |" * steps_run + "\n|---|---|---|---|---|---|" + "---|" * steps_run)
    k = d
    for i, s in enumerate(settings):
        step = f"x{s['step']}" if s["scale"] == "log" else f"{s['step']}"
        print(f"| {s['name']} | {s['start']} | {step} | {fit.c[i]:+.1f} +- {1.96 * fit.error(i):.1f} | {-alone.c[k]:.1f} +- {1.96 * alone.error(k):.1f} | {value(s, x[i]):.3g} |" + f" {new_step(s, -alone.c[k])} |" * steps_run)
        k += d - i
    g, sd = fit.gain(x)
    print(f"\nBest point: {g:+.1f} Elo over the defaults by the fit itself, very roughly [{g - 1.96 * sd:+.1f}, {g + 1.96 * sd:+.1f}] (called 95%, it held the truth in 58% of ordinary simulated cases). "
          f"Slopes start from 0 +- {1.96 * PRIOR['b'][1]:.0f} in the fit; all +- are 95%.\n\n    {env(settings, x)}\n")
    lost = len(missing(req, got, req["batches"]))
    if steps_run:
        print("No candidate: this run only sets the steps.")
    elif lost:
        print(f"No candidate yet: {lost} pairs are missing.")
    else:
        print(f"**This is the candidate**, if no job is still playing. The acceptance match decides (into ci-opponents.json):\n\n    {json.dumps(accept(env(settings, x)))}")


def new_step(s, loss):
    """The step for the tune: SMALLER times the old one if that costs too much. On a log scale that is the factor to that power."""
    if loss <= TOO_LARGE:
        return s["step"]
    return round(s["step"] ** SMALLER if s["scale"] == "log" else s["step"] * SMALLER, 3)


def accept(tuned):
    """The request for mcts-opponents.yml: tuned against the defaults on all openings kept for it."""
    n = sum(l.startswith("fen") for l in open(os.path.join(HERE, "accept-openings.txt")))
    base = "MCTS_QMODE=1 MCTS_ROOTPUCT=1 MCTS_NRESOLVE=1 MCTS_NNUE_SCALE=297 MCTS_VSPREAD=1.0 MCTS_VREF=0.25 MCTS_PTEMP=1.2 MCTS_XCLIP=10"
    return {"max_parallel": 16, "jobs": [{"name": "accept", "get": "", "a_env": tuned, "b": f"env MCTS_NET=../../../policy.mcn MCTS_VNET=../../../own-K186.bin {base} ../../../mcts",
                                         "openings": "../gumbel-search/match/tune/accept-openings.txt", "pairs": math.ceil(n / 16), "shards": 16, "conc": 2, "pin": "0;2"}]}


def main():
    sys.path.insert(0, os.path.dirname(HERE))  # match.py, tc_match.py
    what, a = sys.argv[1], sys.argv[2:]
    if what == "plan":
        parts = plan(json.load(open(a[0])), int(a[1]), a[2])
        print(f"{len(parts)} parts, {sum(h - l for p in parts for l, h in p['todo'])} pairs" + (f", centre {parts[0]['centre']}" if parts else ""))
        if os.environ.get("GITHUB_OUTPUT"):
            open(os.environ["GITHUB_OUTPUT"], "a").write(f"parts={json.dumps(parts)}\nn={len(parts)}\n")
        else:
            print(json.dumps(parts))
    elif what == "play":
        play_part(json.load(open(a[0])), json.loads(a[1]), a[2], a[3])
    elif what == "check":
        check(a[0])
    elif what == "fit":
        report(json.load(open(a[0])), a[1])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
