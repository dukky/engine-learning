"""rating.py THREADS[,THREADS..] [NAME=VALUE..]: ci-match.json for a rating at 10+0.1 on the GitHub runners (4 vCPUs).

Anchors, openings (block 1600-1649 per anchor), clock and draw rules of question 4 (3209 [3184, 3234], one thread), with
today's nets, NNUE and exploration by value spread. NAME=VALUE: further engine options, e.g. MCTS_VLOSS=0.2. One game at a time at every thread count, so
that one thread is the control for four (questions 4 and 13 played two games at once: no control). Options that the shared tree
cannot do (it would search with one thread) are refused. The limit: 4 vCPUs, probably 2 cores with two threads each (the job
prints `lscpu -e`), so this is not the gain on 4 cores. 700 games per thread count.
usage: rating.py 1,4 > ../../../t80-bootstrap/ci-match.json
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NETS = "experiments/t80-bootstrap/nets/"
anchors = json.load(open(HERE + "/../../../t80-bootstrap/anchors-tc.json"))["anchors"]
env = f"MCTS_VNET=$GITHUB_WORKSPACE/{NETS}own-B.bin MCTS_QMODE=1 MCTS_ROOTPUCT=1 MCTS_NRESOLVE=1 MCTS_NNUE_SCALE=309 MCTS_VSPREAD=1.0 MCTS_VREF=0.25 MCTS_PTEMP=1.2 MCTS_XCLIP=10"
# the table of tests/options.rs says which options need the one-thread search; their value that is no change:
refused = set(re.findall(r'\("(MCTS_\w+)", [^\n]*, Refused\)', open(HERE + "/../../tests/options.rs").read()))
off = {"MCTS_ROOTPUCT": "1", "MCTS_PUCT": "1"}
assert "MCTS_GRAPH" in refused and "MCTS_ROOTPUCT" in refused, "cannot read tests/options.rs"
for o in sys.argv[2:]:
    k, eq, v = o.partition("=")
    if not eq or not k.startswith("MCTS_") or k in ("MCTS_THREADS", "MCTS_NET", "MCTS_VNET"):
        sys.exit(f"{o}: not an engine option to add here")
    if k in refused and v != off.get(k, "0") and sys.argv[1] != "1":
        sys.exit(f"{o}: the shared tree cannot do this, the engine would search with one thread")
configs = [{"name": f"t{t}-mcts-{a['name']}", "opp": "anchor", "anchor": a["name"], "env": " ".join([env, f"MCTS_THREADS={t}"] + sys.argv[2:]),
            "net": "own/policy-2048-long.mcn", "fetch_net": "policy-2048-long.mcn 0d0c5e25b191068e500288ad1b9df91a2ce4e6c0512be5ad709ac69a21920a82 a b", "a_nnue": "cc39ca13c7a08c4fe1b486d5b1133f32e879887c", "shards": 2, "skip": 1600, "concurrency": 1}
           for t in map(int, sys.argv[1].split(",")) for a in anchors]
json.dump({"tc": "10+0.1", "openings": "openings-b.txt", "pairs_per_shard": 25, "configs": configs}, sys.stdout, indent=1)
print()
