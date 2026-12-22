"""rating.py THREADS[,THREADS..] [NAME=VALUE..]: ci-match.json for a rating at 10+0.1 on the GitHub runners (4 vCPUs).

Anchors, openings (block 1600-1649 per anchor), clock and draw rules of question 4 (3209 [3184, 3234], one thread), with
today's nets and NNUE. NAME=VALUE: further engine options, e.g. MCTS_VLOSS=0.2. More than one thread: one game at a time.
700 games per thread count. usage: rating.py 4 > ../../../t80-bootstrap/ci-match.json
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NETS = "experiments/t80-bootstrap/nets/"
anchors = json.load(open(HERE + "/../../../t80-bootstrap/anchors-tc.json"))["anchors"]
env = f"MCTS_VNET=$GITHUB_WORKSPACE/{NETS}v1.mcn MCTS_QMODE=1 MCTS_ROOTPUCT=1 MCTS_NRESOLVE=1 MCTS_NNUE_SCALE=309"
configs = [{"name": f"t{t}-mcts-{a['name']}", "opp": "anchor", "anchor": a["name"], "env": " ".join([env, f"MCTS_THREADS={t}"] + sys.argv[2:]),
            "net": NETS + "p1b.mcn", "a_nnue": "cc39ca13c7a08c4fe1b486d5b1133f32e879887c", "shards": 2, "skip": 1600, "concurrency": 1 if t > 1 else 2}
           for t in map(int, sys.argv[1].split(",")) for a in anchors]
json.dump({"tc": "10+0.1", "openings": "openings-b.txt", "pairs_per_shard": 25, "configs": configs}, sys.stdout, indent=1)
print()
