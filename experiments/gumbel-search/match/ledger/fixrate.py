"""How many decisive errors (ledger positions) each variant avoids; Stockfish judges the moves. Selected positions: a change of any kind fixes some, so compare with the control."""
import json,subprocess,os,sys,chess,chess.engine
N=os.environ.get('MCTS_WORK','./')+'el/experiments/t80-bootstrap/nets/'
R=[json.loads(l) for f in sys.argv[1].split(',') for l in open(f)]; R=[r for r in R if 'G' in r]
V=[a.split(' ') for a in sys.argv[3:]]
sf=chess.engine.SimpleEngine.popen_uci('stockfish'); sf.configure({'Threads':1,'Hash':64})
JF='judge-fix.json'; J=json.load(open(JF)) if os.path.exists(JF) else {}
def loss(r,m):
    k=r['fen']+m
    if k not in J:
        b=chess.Board(r['fen']); b.push_uci(m)
        J[k]=1.0 if b.is_checkmate() else .5 if b.is_game_over() else 1-sf.analyse(b,chess.engine.Limit(nodes=400000))['score'].pov(b.turn).wdl(model='sf').expectation()
    return r['es']-J[k]
for v in V:
    nodes=v[0]; env=dict(os.environ,MCTS_NET=N+'p1.mcn',MCTS_VNET=N+'v1.mcn',MCTS_QMODE='1',MCTS_ROOTPUCT='1',MCTS_CONVERT='0',**dict(x.split('=') for x in v[1:]))
    p=subprocess.Popen([sys.argv[2]],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1,env=env); ms=0; L=[]
    for r in R:
        p.stdin.write(f"ucinewgame\nposition fen {r['fen']}\ngo nodes {nodes}\n")
        while True:
            l=p.stdout.readline()
            if ' time ' in l: ms+=int(l.split(' time ')[1].split()[0])
            if l.startswith('bestmove'): break
        L.append(loss(r,l.split()[1]))
    p.kill(); by={}
    for r,x in zip(R,L): by.setdefault(r['cls'],[]).append(x)
    print(' '.join(v).ljust(44),f"ms {ms} mean loss {sum(L)/len(L):.3f} good (<=0.05) {sum(x<=.05 for x in L)}/{len(L)} ",{k:f"{sum(x<=.05 for x in y)}/{len(y)}" for k,y in by.items()},flush=True)
json.dump(J,open(JF,'w')); sf.quit()
