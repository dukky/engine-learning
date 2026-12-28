# change of the rating between two runs on the same anchors and openings: resample the openings, fit both (paired_rating.py DIR_OLD DIR_NEW, the runs' artifacts)
import sys,json,glob,collections,random
sys.path.insert(0, __file__.rsplit("/", 1)[0])  # run from the repository root
from fit_anchors import fit
R={a["name"]:a["ccrl"] for a in json.load(open("experiments/t80-bootstrap/anchors-tc.json"))["anchors"]}
def load(d):
    p=collections.defaultdict(lambda:collections.defaultdict(list)); bad=collections.Counter(); ms=n=ev=0
    for f in glob.glob(d+"/*t1-mcts*/*.jsonl"):
        a=f.split("/")[-1][len("games-t1-mcts-"):].rsplit("-",1)[0]
        for l in open(f):
            g=json.loads(l); p[a][g["start"]].append(g["res_a"])
            if g["reason"].split()[0] in("time","hung","illegal"): bad[g["reason"].split()[0],g["res_a"]]+=1
            x=g["ms"][0 if g["first_mover_a"] else 1::2]; ms+=sum(x);n+=len(x);ev+=g["nodes"]["a"]
    print(d,"ms a move %.0f, evaluated leaves a move %.0f"%(ms/n,ev/n),dict(bad)); return p
A,B=load(sys.argv[1]),load(sys.argv[2])
X={a:[(sum(A[a][o])/2,sum(B[a][o])/2) for o in A[a] if len(A[a][o])==2==len(B[a].get(o,[]))] for a in A}
print(sum(map(len,X.values())),"paired openings")
def diff(x): return fit([(R[a],sum(v[1] for v in y),len(y)) for a,y in x.items()])-fit([(R[a],sum(v[0] for v in y),len(y)) for a,y in x.items()])
rng=random.Random(1); b=sorted(diff({a:rng.choices(y,k=len(y)) for a,y in X.items()}) for _ in range(2000))
d=diff(X); print("change %+.0f [%+.0f, %+.0f], widened by 15%%: [%+.0f, %+.0f]"%(d,b[50],b[1949],d+1.15*(b[50]-d),d+1.15*(b[1949]-d)))
