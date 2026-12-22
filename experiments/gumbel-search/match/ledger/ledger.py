"""Classify lost games by LEDGER-RULES.txt. Needs scan.jsonl."""
import json,subprocess,os,re,sys,chess,chess.engine
S=os.environ.get('MCTS_WORK','./'); N=S+'el/experiments/t80-bootstrap/nets/'
B=40000
class Eng:
    def __init__(s,cmd,env={}):
        s.p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env=dict(os.environ,**env))
    def go(s,fen,lim):
        s.p.stdin.write(f'ucinewgame\nposition fen {fen}\ngo {lim}\n'); L=[]
        while True:
            l=s.p.stdout.readline().strip(); L.append(l)
            if l.startswith('bestmove'): return L
M=Eng(['./mcts_uci.led'],dict(MCTS_NET=N+'p1.mcn',MCTS_VNET=N+'v1.mcn',MCTS_QMODE='1',MCTS_ROOTPUCT='1',MCTS_DEBUG='300',MCTS_CONVERT='0'))
V=Eng(['./v2-engine'])
def mcts(fen,n):
    L=M.go(fen,f'nodes {n}'); e={}
    for l in L:
        m=re.match(r'(\S+) prior (\S+) visits (\d+) q (\S+)',l)
        if m: e[m[1]]=(float(m[2]),int(m[3]),float(m[4]))
    q=max(e.values(),key=lambda t:t[1])[2] if e else None
    return L[-1].split()[1],e,q
def v2(fen,d):
    c=None
    for l in V.go(fen,f'depth {d}'):
        m=re.search(r'score (cp|mate) (-?\d+)',l)
        if m: c=int(m[2]) if m[1]=='cp' else (10000 if int(m[2])>0 else -10000)
    return c
sf=chess.engine.SimpleEngine.popen_uci('stockfish'); sf.configure({'Threads':1,'Hash':128})
E=lambda s: s.wdl(model='sf').expectation()
def judge(b,mv):
    b.push(mv)
    try:
        if b.is_checkmate(): return 1.0
        if b.is_game_over(): return 0.5
        return 1-E(sf.analyse(b,chess.engine.Limit(nodes=1000000))['score'].pov(b.turn))
    finally: b.pop()
done=sum(1 for _ in open('ledger.'+sys.argv[1]+'.jsonl')) if os.path.exists('ledger.'+sys.argv[1]+'.jsonl') else 0
out=open('ledger.'+sys.argv[1]+'.jsonl','a')
for gi,l in enumerate(open('scan.'+sys.argv[1]+'.jsonl')):
    if gi<done: continue
    g=json.loads(l); R=g['rows']; best=None
    for i in range(len(R)-1):
        fen,m,e,cp,pv=R[i]
        if (fen.split()[1]=='w')!=g['a_white'] or e<0.25: continue
        d=e-(1-R[i+1][2])
        if best is None or d>best[0]: best=(d,i)
    r=dict(game=gi,cls=None)
    if best is None or best[0]<0.05: r['cls']='GRADUAL'
    else:
        i=best[1]; fen,m,e,_,_=R[i]; b=chess.Board(fen); P=chess.Move.from_uci(m)
        inf=sf.analyse(b,chess.engine.Limit(nodes=1000000),multipv=4)
        cand={x['pv'][0].uci():E(x['score'].pov(b.turn)) for x in inf}
        J={}
        def loss(u):
            if u not in J: J[u]=cand[u] if u in cand else judge(b,chess.Move.from_uci(u))
            return max(cand.values())-J[u]
        lp=loss(m); r.update(ply=i,fen=fen,played=m,es=max(cand.values()),drop=lp,men=len(b.piece_map()))
        if lp<0.10: r['cls']='GRADUAL'
        else:
            mv,ed,q=mcts(fen,B); mv8,ed8,q8=mcts(fen,8*B)
            good=[u for u in cand if loss(u)<=0.05]; G=max(good,key=lambda u:ed.get(u,(0,0,0))[0])
            def own(u):
                b.push(chess.Move.from_uci(u)); 
                try:
                    if b.is_checkmate(): return 1.0
                    if b.is_game_over(): return 0.0
                    f=b.fen()
                finally: b.pop()
                x=mcts(f,B); return -x[2]
            vp,vg=own(m),own(G)
            r.update(at1=mv,l1=loss(mv),at8=mv8,l8=loss(mv8),G=G,priorG=ed8[G][0],visG=ed8[G][1]/max(1,sum(x[1] for x in ed8.values())),priorP=ed8[m][0],rootq=q,vp=vp,vg=vg)
            r['cls']=('NOT REPRODUCED' if r['l1']<0.05 else 'TOO FEW SIMS' if r['l8']<0.05 else 'VALUE ERROR' if vp>=vg else 'POLICY MISS' if r['priorG']<0.05 or r['visG']<0.02 else 'SELECTION')
            # tactic flag
            bp=b.copy(); bp.push(P); bg=b.copy(); bg.push(chess.Move.from_uci(G)); run=0; r['tactic']=None
            if bg.is_game_over(): r['tactic']=0
            elif not bp.is_game_over():
                for d in range(1,12):
                    a,c=v2(bp.fen(),d),v2(bg.fen(),d)
                    ok=a is not None and c is not None and a-c>=100
                    run=run+1 if ok else 0
                    if run==2: r['tactic']=d-1; break
    out.write(json.dumps(r)+'\n'); out.flush()
