"""Judge positions with Stockfish, then policies (top-1, mean -log p of the judge's move) and values at one node."""
import json,random,subprocess,sys,math,glob,re,os,pickle
from concurrent.futures import ThreadPoolExecutor
import chess
G=os.path.dirname(os.path.abspath(__file__)); SF="/opt/homebrew/bin/stockfish"; N=1500
def proc(cmd,env=None): return subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1,env=env)
def say(p,x): p.stdin.write(x+"\n"); p.stdin.flush()
def upto(p,w):
    o=[]
    for l in p.stdout:
        o.append(l)
        if l.startswith(w): return o
    raise SystemExit("gone")
if not os.path.exists(G+"/pos.pkl"):
    R=random.Random(72); games=[json.loads(l) for f in sorted(glob.glob(G+"/q71*.jsonl")) for l in open(f)]; seen=set(); fens=[]
    while len(fens)<N:
        g=R.choice(games); b=chess.Board(g["start"][4:]); k=R.randrange(0,min(len(g["moves"]),160))
        for m in g["moves"][:k]: b.push_uci(m)
        key=" ".join(b.fen().split()[:4])
        if key in seen or b.legal_moves.count()<4 or b.halfmove_clock>40: continue
        seen.add(key); fens.append(b.fen())
    def judge(part):
        p=proc([SF]); say(p,"uci"); upto(p,"uciok"); say(p,"setoption name Hash value 64"); out=[]
        for f in part:
            say(p,"ucinewgame"); say(p,"position fen "+f); say(p,"go nodes 300000"); o=upto(p,"bestmove")
            i=[l for l in o if " score " in l and "bound" not in l][-1]; t=i.split(); k=t.index("score")
            cp=int(t[k+2]) if t[k+1]=="cp" else (10000 if int(t[k+2])>0 else -10000)
            out.append((f,o[-1].split()[1],cp))
        say(p,"quit"); return out
    with ThreadPoolExecutor(4) as ex: J=[x for r in ex.map(judge,[fens[i::4] for i in range(4)]) for x in r]
    pickle.dump(J,open(G+"/pos.pkl","wb"))
J=pickle.load(open(G+"/pos.pkl","rb"))
def lc0(net,batch):
    p=proc(["/opt/homebrew/bin/lc0"]); say(p,"uci"); upto(p,"uciok")
    for o in (f"WeightsFile value {G}/nets/{net}.pb.gz","Backend value metal","VerboseMoveStats value true","PolicyTemperature value 1.0","Threads value 1","MinibatchSize value 1","MaxPrefetch value 0","NNCacheSize value 0"): say(p,"setoption name "+o)
    out=[]
    for f,_,_ in J:
        say(p,"position fen "+f); say(p,"go nodes 1"); d={}; v=None
        for l in upto(p,"bestmove"):
            m=re.match(r"info string (\S+) .*\(P:\s*([\d.]+)%\)",l)
            if m and m[1]!="node": d[m[1]]=float(m[2])/100
            if l.startswith("info string node"): v=float(re.search(r"\(V:\s*([-\d.]+)\)",l)[1])
        out.append((d,v))
    say(p,"quit"); return out
def ours(net):
    env=dict(os.environ,MCTS_NET=net); r=subprocess.run([G+"/../mcts-gpu/mcts","inputs"],input="\n".join(f for f,_,_ in J)+"\n",capture_output=True,text=True,env=env); out=[]
    for (f,_,_),l in zip(J,r.stdout.splitlines()):
        b=chess.Board(f); lg={int(a):float(c) for a,c in (x.split(":") for x in l.split("\t")[2].split())}; d={}
        for m in b.legal_moves:
            a,c=(m.from_square,m.to_square) if b.turn else (m.from_square^56,m.to_square^56)
            if m.promotion in (None,chess.QUEEN): i=a*64+c
            else: continue
            if i in lg: d[m.uci()]=lg[i]
        rest=[v for i,v in lg.items() if i>=4096]; mx=max(lg.values()); z=sum(math.exp(v-mx) for v in lg.values())
        out.append(({k:math.exp(v-mx)/z for k,v in d.items()},None))
    return out
def vstat(vals):
    # best single scale: judge's expected score against tanh(k atanh(v)) in W-L units
    y=[math.tanh(cp/300) for _,_,cp in J]; best=None
    for k in [x/20 for x in range(4,81)]:
        e=sum((math.tanh(k*math.atanh(max(-.999,min(.999,v))))-t)**2 for v,t in zip(vals,y))/len(y)
        if best is None or e<best[0]: best=(e,k)
    return best
import statistics as st
def show(name,o):
    t1=[max(d,key=d.get)==m if d else False for (d,_),(_,m,_) in zip(o,J)]; nl=[-math.log(max(d.get(m,1e-4),1e-4)) for (d,_),(_,m,_) in zip(o,J)]
    s=f"{name:22s} top-1 {100*st.mean(t1):.1f}%  -log p {st.mean(nl):.3f} +- {1.96*st.stdev(nl)/len(nl)**.5:.3f}  p<2% on it: {100*st.mean(x>-math.log(.02) for x in nl):.1f}%"
    if o[0][1] is not None: e,k=vstat([v for _,v in o]); s+=f"  value error {e:.4f} (scale {k})"
    print(s,flush=True); return nl
res={}
for n in ("p1b","policy-18","policy-18-more"): res[n]=show(n,ours(f"{G}/../mcts-gpu/experiments/t80-bootstrap/nets/{n}.mcn"))
res["policy-2048-xl"]=show("policy-2048-xl",ours(f"{G}/../mcts-gpu/policy.mcn"))
for n in ("744204","703810","591226","42850","752187","791556"): res[n]=show("Lc0 "+n,lc0(n,1))
