import subprocess,sys,os,re,statistics as st,json
games=json.load(open("games100.json"))
env=dict(os.environ)
def run(exe,extra,th,sims,gi,hashmb):
    e=dict(env,**extra); p=subprocess.Popen([exe],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,env=e)
    g=G[gi]; out=[]; t=0
    def put(x): p.stdin.write(x+"\n"); p.stdin.flush()
    put("uci"); put(f"setoption name Threads value {th}"); 
    if hashmb: put(f"setoption name Hash value {hashmb}")
    put("isready")
    for k in range(10,40,3):
        put(f"position fen {g[0]} moves {' '.join(g[1][:k])}" if g[0]!="startpos" else f"position startpos moves {' '.join(g[1][:k])}"); put(f"go nodes {sims}")
        while True:
            l=p.stdout.readline()
            if l.startswith("info depth"): ms=int(re.search(r"time (\d+)",l)[1]); n=int(re.search(r"nodes (\d+)",l)[1]); last=(l.split("nps")[0].split("time")[0],ms)
            if l.startswith("bestmove"): out.append((l.split()[1],n)); t+=last[1]; break
    put("quit"); p.wait(); return t,out
G=[]
for g in (games if isinstance(games,list) else games.values()):
    G.append((g.get("fen"),g["moves"]) if isinstance(g,dict) else g[:2])
G=[(g["fen"] or "startpos",g["moves"]) for g in games]

A,B,sims,hb,n=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); th=int(sys.argv[6]) if len(sys.argv)>6 else 1
for gi in range(0,n):
    r=[[],[]]; o=[None,None]
    for rep in range(6):
        for k in ((0,1),(1,0))[rep%2]:
            t,o[k]=run([A,B][k],{},th,sims,gi,[None,hb or None][k]); r[k].append(t)
    d=sum(x!=y for x,y in zip(*o)); print(gi,r,round(sum(sorted(r[1])[:4])/sum(sorted(r[0])[:4]),4),"different",d,flush=True)
