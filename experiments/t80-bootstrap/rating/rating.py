#!/usr/bin/env python3
"""A rating of the Monte Carlo engine near the CCRL Blitz scale, played as Rustduck's ladder plays (MATCHES.md, question 73).

The anchor recipes, the build steps, the clock scaling (runner_profile.py) and the fit (ccrl_ladder.py) are those of
dukky/rustduck at the commit the request pins, checked out beside this repository by .github/workflows/mcts-rating.yml:
nothing of them is copied here. The steps that live inside its ladder workflow are read out of that file and run as they are.

usage: rating.py plan REQUEST MAIN            matrix and settings for the workflow, as key=value lines
       rating.py build MAIN                   run the ladder's own steps STEPS here, for the anchor in $J
       rating.py engine OUT THREADS ROOT      the command that starts our engine with the played settings
       rating.py play MAIN                    scale the clock and play the games of $J (engines/ is in this directory)
       rating.py report REQUEST MAIN DIR      fit each arm, compare the arms; markdown to stdout
       rating.py compare REQUEST MAIN BEFORE AFTER    the games of two runs of one request: each arm after less before, by anchor and opening
"""
import collections, glob, json, os, random, re, shlex, stat, subprocess, sys, threading, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
LADDER = ".github/workflows/ccrl-ladder.yml"
# what the ladder's build step takes from its matrix
RECIPE = ("repo", "ref", "kind", "pkg", "bin", "dir", "make_args", "out", "net_url", "net_sha256", "net_path", "asset_url", "asset_sha256", "asset_env", "asset_lib")
STEPS = ("Build ${{ matrix.name }}", "Fetch fastchess and openings", "Build Stockfish 10 (CCRL speed benchmark)")
DRAW = "-draw movenumber=40 movecount=8 score=10"  # as the ladder
RESIGN = "-resign movecount=3 score=600 twosided=true"  # the ladder lets one side resign; our scores are not calibrated, so both must agree


def recipes(main):
    """name -> build recipe, from both anchor files of the main repository."""
    out = {}
    for f in ("anchors.json", "anchors-elite.json"):
        for a in json.load(open(f"{main}/scripts/{f}"))["anchors"]:
            out[a["name"]] = a
    return out


def plan(req, main):
    """The jobs: arm x anchor x shard. An arm may name fewer anchors (the smoke request does)."""
    known, jobs = recipes(main), []
    for arm, a in req["arms"].items():
        for name in a.get("anchors", req["anchors"]):
            if name not in req["anchors"] or name not in known:
                sys.exit(f"unknown anchor {name}")
            r = known[name]
            for s in range(req["shards"]):
                # the ladder's rule: every anchor and shard its own openings; the same in both arms, so that they can be compared
                seed = f"{req['seed']}{s}{zlib.crc32(name.encode()) % 100000:05d}"
                jobs.append({"arm": arm, "threads": a["threads"], "at_once": a["at_once"], "name": name, "shard": s, "tc": req["tc"],
                             "rounds": req["rounds"], "seed": seed, "options": " ".join(r["options"]), **{k: r[k] for k in RECIPE if k in r}})
    return jobs


def ladder_step(main, name):
    """(script, environment) of a step of the ladder's workflow, and the workflow's own variables."""
    text = open(f"{main}/{LADDER}").read()
    env = {k: v.split(" #")[0].strip() for k, v in re.findall(r"^  ([A-Z0-9_]+): (.+)$", re.search(r"^env:\n((?:  .*\n)+)", text, re.M)[1], re.M)}
    lines = text.split("\n")
    at = [i for i, l in enumerate(lines) if l == f"      - name: {name}"]
    if len(at) != 1:
        sys.exit(f"{len(at)} steps named {name!r} in {LADDER}")
    i = next(i for i in range(at[0], len(lines)) if lines[i] == "        run: |") + 1
    body = []
    while i < len(lines) and (not lines[i].strip() or lines[i].startswith(" " * 10)):
        body.append(lines[i][10:]); i += 1
    script = "\n".join(body).rstrip() + "\n"
    if "${{" in script:
        sys.exit(f"step {name!r} uses a workflow expression")
    return script, env


def build(main, j):
    os.makedirs("engines", exist_ok=True)
    for name in STEPS:
        script, env = ladder_step(main, name)
        env = {**{k: v for k, v in os.environ.items() if k not in ("J", "T")}, **env, "NAME": j["name"], **{k.upper(): j.get(k, "") for k in RECIPE}}
        print(f"== {name}", flush=True)
        subprocess.run(["bash", "-e", "-c", script], env=env, check=True)


def engine(out, threads, root):
    """No `Hash`: setting it switches the compact tree off (question 57). So our memory has no limit; `play` records it."""
    settings = open(os.path.dirname(HERE) + "/played-settings.txt").read().split()
    env = [f"MCTS_NET={root}/policy.mcn", f"MCTS_VNET={root}/own-K186.bin", *settings, f"MCTS_THREADS={threads}"]
    with open(out, "w") as f:
        f.write("#!/bin/sh\nexec env " + " ".join(map(shlex.quote, env)) + f' {shlex.quote(root + "/mcts")} "$@"\n')
    os.chmod(out, os.stat(out).st_mode | stat.S_IXUSR)
    # does it search as asked? The threads of the compact tree report as "crew"
    r = subprocess.run([out], input="uci\nisready\nposition startpos\ngo movetime 1000\nquit\n", text=True, capture_output=True, env={**os.environ, "MCTS_PARSTAT": "1"})
    print(r.stdout, r.stderr)
    if "bestmove" not in r.stdout or "one thread only" in r.stdout or ("crew:" in r.stderr) != (threads > 1):
        sys.exit("our engine does not search as asked")


def cores(text):
    """One CPU of each core, from `lscpu -p=CPU,CORE`."""
    first = {}
    for l in text.split("\n"):
        if l and l[0] != "#":
            cpu, core = l.split(",")[:2]
            first.setdefault(core, cpu)
    return list(first.values())


def commands(j, main, cpus):
    """(clock scaling, match without its clock). One-thread games keep to a core each; with 4 threads we need every CPU."""
    pin = []
    if j["threads"] == 1:
        if len(cpus) < j["at_once"]:
            sys.exit(f"{len(cpus)} cores for {j['at_once']} games")
        pin = ["taskset", "-c", ",".join(cpus[:j["at_once"]])]
    tag = f"{j['arm']}-{j['name']}-{j['shard']}"
    # "loaded": Stockfish 10 in as many copies as there are games at once, on the same CPUs; with one game that is CCRL's own method
    prof = [*pin, "python3", "-I", f"{main}/scripts/runner_profile.py", "--label", tag, "--concurrency", str(j["at_once"]),
            "--sf10", "engines/sf10", "--mode", "loaded", "--tc", j["tc"], "--json", f"runner-{tag}.json"]
    match = [*pin, "engines/fastchess",
             "-engine", f"cmd=engines/{j['arm']}", f"name={j['arm']}",
             "-engine", f"cmd=engines/{j['name']}", f"name={j['name']}", "option.Hash=256", *j["options"].split(),
             "-each", "proto=uci", "tc=TC", "-rounds", str(j["rounds"]), "-repeat", "-concurrency", str(j["at_once"]),
             "-openings", "file=8moves_v3.pgn", "format=pgn", "order=random", "-srand", j["seed"],
             *DRAW.split(), *RESIGN.split(), "-recover", "-pgnout", f"file=games-{tag}.pgn", "-ratinginterval", "10"]
    return prof, match


def watch(path, stop):
    """Every 5 s: the largest peak memory of our engine and the least free memory of the runner, in MB."""
    peak, free = 0, 1 << 30
    while not stop.wait(5):
        for pid in subprocess.run(["pgrep", "-x", "mcts"], text=True, capture_output=True).stdout.split():
            try:
                peak = max([peak] + [int(l.split()[1]) // 1024 for l in open(f"/proc/{pid}/status") if l.startswith("VmHWM")])
            except OSError:
                pass
        free = min([free] + [int(l.split()[1]) // 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable")])
        with open(path + ".tmp", "w") as f:
            json.dump({"peak_mb": peak, "least_free_mb": free}, f)
        os.replace(path + ".tmp", path)  # never half written, whenever the job ends


def play(main, j):
    prof, match = commands(j, main, cores(subprocess.run(["lscpu", "-p=CPU,CORE"], text=True, capture_output=True, check=True).stdout))
    tc = subprocess.run(prof, text=True, stdout=subprocess.PIPE, check=True).stdout.strip()
    match[match.index("tc=TC")] = f"tc={tc}"
    print(" ".join(match), flush=True)
    stop = threading.Event()
    w = threading.Thread(target=watch, args=(f"memory-{j['arm']}-{j['name']}-{j['shard']}.json", stop))
    w.start()
    try:
        return subprocess.run(match).returncode
    finally:
        stop.set(); w.join()


def pair_scores(L, files, arm):
    """(anchor, shard, opening) -> our score over the two games, of complete pairs."""
    got = collections.defaultdict(dict)
    for f in files:
        shard = f.rsplit("-", 1)[1]
        for g in L.iter_games(f):
            if g.get("Result") not in ("1-0", "0-1", "1/2-1/2"):
                continue
            white = g["White"] == arm
            got[g["Black"] if white else g["White"], shard, g["_opening"]][white] = 0.5 if g["Result"][1] == "/" else float((g["Result"] == "1-0") == white)
    return {k: sum(v.values()) for k, v in got.items() if len(v) == 2}


def difference(L, ccrl, a, b, boots=2000):
    """Rating of b less that of a on the openings both have played, with a 95% interval from resampling openings."""
    both = collections.defaultdict(list)
    for k in a.keys() & b.keys():
        both[k[0]].append((a[k], b[k]))
    if not both:
        return None
    both = {n: sorted(v) for n, v in sorted(both.items())}

    def diff(d):
        r = [L.ml_rating([{"ccrl": ccrl[n], "games": 2 * len(v), "score": sum(x[i] for x in v) / (2 * len(v))} for n, v in d.items()]) for i in (0, 1)]
        return r[1] - r[0]
    rnd = random.Random(1)
    bs = sorted(diff({n: rnd.choices(v, k=len(v)) for n, v in both.items()}) for _ in range(boots))
    return diff(both), bs[int(boots * 0.025)], bs[int(boots * 0.975) - 1], sum(map(len, both.values()))


def report(req, main, where):
    sys.path.insert(0, f"{main}/scripts")
    import ccrl_ladder as L
    ccrl = {n: r for n, (r, _) in req["anchors"].items()}
    with open("anchors-used.json", "w") as f:
        json.dump({"anchors": [{"name": n, "ccrl": r, "ccrl_err": e} for n, (r, e) in req["anchors"].items()]}, f)
    print(f"Clock {req['tc']} scaled to each runner by Stockfish 10's speed; CCRL Blitz one-CPU ratings of {req['ratings_date']}; the anchors play with one thread. "
          "**Self-tested on the CCRL Blitz scale, not an official CCRL rating.**\n", flush=True)
    pairs, bad = {}, False
    want = 2 * req["rounds"] * req["shards"]
    for arm, a in req["arms"].items():
        files = sorted(glob.glob(f"{where}/**/games-{arm}-*.pgn", recursive=True))
        if not files:
            print(f"## {arm}: no games\n", flush=True); bad = True
            continue
        bad |= subprocess.run([sys.executable, f"{main}/scripts/ccrl_ladder.py", "--anchors", "anchors-used.json", "--engine", arm, "--json", f"results-{arm}.json", *files]).returncode != 0
        pairs[arm] = pair_scores(L, files, arm)
        n, ends = collections.Counter(), collections.Counter()
        for f in files:
            for g in L.iter_games(f):
                if g.get("Result") == "*":
                    ends["not finished"] += 1
                    continue
                n[g["Black"] if g["White"] == arm else g["White"]] += 1
                t = g.get("Termination", "")
                if t not in ("normal", "adjudication"):
                    ends[f"{t}, lost by {'nobody' if g['Result'][1] == '/' else 'us' if (g['White'] == arm) == (g['Result'] == '0-1') else 'the anchor'}"] += 1
        short = {x: n[x] for x in a.get("anchors", req["anchors"]) if n[x] != want}
        mem = [json.load(open(f)) for f in glob.glob(f"{where}/**/memory-{arm}-*.json", recursive=True)]
        run = [json.load(open(f)) for f in glob.glob(f"{where}/**/runner-{arm}-*.json", recursive=True)]
        print(f"\nUnusual ends of games: {dict(ends) or 'none'}. Anchors without all {want} games: {short or 'none'}.")
        if mem:
            print(f"Peak memory of one process of ours: {max(m['peak_mb'] for m in mem)} MB; least free on a runner: {min(m['least_free_mb'] for m in mem)} MB.")
        if run:
            fs = sorted(r["factor"] for r in run)
            print(f"Clock factors {fs[0]:.2f} to {fs[-1]:.2f}, mean {sum(fs) / len(fs):.2f}; CPUs: {dict(collections.Counter(r['model'] for r in run))}")
        print(flush=True)
    if len(pairs) == 2:
        (x, a), (y, b) = pairs.items()
        d = difference(L, ccrl, a, b)
        if d:
            print(f"**{y} over {x}: {d[0]:+.0f} [{d[1]:+.0f}, {d[2]:+.0f}]** on {d[3]} openings that both played against the same anchor (the anchors' own errors largely cancel here).")
    return int(bad)


def compare(req, main, before, after):
    sys.path.insert(0, f"{main}/scripts")
    import ccrl_ladder as L
    ccrl = {n: r for n, (r, _) in req["anchors"].items()}
    for arm in req["arms"]:
        a, b = (pair_scores(L, sorted(glob.glob(f"{d}/**/games-{arm}-*.pgn", recursive=True)), arm) for d in (before, after))
        d = difference(L, ccrl, a, b)
        print(f"{arm}: after less before " + (f"{d[0]:+.0f} [{d[1]:+.0f}, {d[2]:+.0f}] on {d[3]} openings that both runs played against the same anchor ({len(a)} and {len(b)} pairs)" if d else "no common openings"))


def main():
    c, a = sys.argv[1], sys.argv[2:]
    if c == "plan":
        req = json.load(open(a[0]))
        jobs = plan(req, a[1])
        print("matrix=" + json.dumps({"include": jobs})); print(f"par={req['max_parallel']}")
    elif c == "build":
        build(a[0], json.loads(os.environ["J"]))
    elif c == "engine":
        engine(a[0], int(a[1]), a[2])
    elif c == "play":
        return play(a[0], json.loads(os.environ["J"]))
    elif c == "compare":
        compare(json.load(open(a[0])), *a[1:])
    elif c == "report":
        return report(json.load(open(a[0])), a[1], a[2])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
