import json,sys,re,os
sys.argv=[sys.argv[0],'x']+sys.argv[1:]
src=open('ledger.py').read(); exec(src[:src.index('done=sum')])
def v2n(fen,d):
    n=0; L=V.go(fen,f'depth {d}')
    for l in L:
        m=re.search(r' nodes (\d+)',l)
        if m: n=int(m[1])
    return L[-1].split()[1],n
out=open('ledger2.%s.jsonl'%sys.argv[3],'a')
R=[json.loads(l) for f in sys.argv[4:] for l in open(f)]
done=set()
try: done={(json.loads(l)['fen'],json.loads(l)['played']) for l in open('ledger2.%s.jsonl'%sys.argv[3])}
except Exception: pass
k,n=map(int,sys.argv[2].split('/'))
R=[r for r in R if r['cls'] in ('VALUE ERROR','NOT REPRODUCED','TOO FEW SIMS')][k::n]
for r in R:
    if (r['fen'],r['played']) in done: continue
    b=chess.Board(r['fen']); b.push_uci(r['played']); X=b.fen()
    if b.is_game_over(): continue
    i=sf.analyse(b,chess.engine.Limit(nodes=1000000)); top=E(i['score'].pov(b.turn)); rep=i['pv'][0].uci(); J={rep:top}
    def loss(u):
        if u not in J: J[u]=judge(b,chess.Move.from_uci(u))
        return top-J[u]
    mv,e,q=mcts(X,B); b.push_uci(rep); y=0 if b.is_game_over() else mcts(b.fen(),B)[2]; b.pop()
    if y==0 and rep: b.push_uci(rep); y=(-1.0 if b.is_checkmate() else 0.0) if b.is_game_over() else y; b.pop()
    ok=loss(mv)<=0.10
    cls='SEEN' if ok else 'HIDDEN REPLY' if -y-q>=0.15 else 'DEEPER'
    ab={}
    for d in (4,6,8,10):
        m,nn=v2n(X,d); ab[d]=(m,loss(m)<=0.10,nn)
    tot=max(1,sum(x[1] for x in e.values()))
    out.write(json.dumps(dict(cls1=r['cls'],cls2=cls,fen=r['fen'],played=r['played'],R=rep,top=top,mv=mv,lmv=loss(mv),priorR=e[rep][0],visR=e[rep][1]/tot,q=q,qR=-y,ab=ab))+'\n'); out.flush()
