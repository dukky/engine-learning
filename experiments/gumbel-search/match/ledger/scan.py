"""Stockfish (black box) scores every position of lost games; expected-score drop of each MCTS move."""
import json,glob,chess,chess.engine,sys,os
K=sys.argv[1]; n_sh=int(sys.argv[2])
S=os.environ.get('MCTS_WORK','./')+'ci-50977175763/'
g=[]
for run,n in (('ci-50977175763',60),('ci-50995571623',40)):
    x=[json.loads(l) for f in sorted(glob.glob(S.replace('ci-50977175763/',run+'/')+'*/*.jsonl')) for l in open(f)]
    g+=[y for y in x if y['res_a']==0.0][:n]
sf=chess.engine.SimpleEngine.popen_uci('stockfish'); sf.configure({'Threads':1,'Hash':64})
def ex(info,turn):
    s=info['score'].pov(turn)
    return s.wdl(model='sf').expectation(), s.score(mate_score=10000)
import os
done=sum(1 for _ in open('scan.'+K+'.jsonl')) if os.path.exists('scan.'+K+'.jsonl') else 0
out=open('scan.'+K+'.jsonl','a')
g=g[int(K)::n_sh]
for k,x in enumerate(g):
    if k<done: continue
    b=chess.Board() if x['start']=='startpos' else chess.Board(x['start'][4:])
    rows=[]
    for m in x['moves']+[None]:
        if b.is_game_over(): 
            rows.append((b.fen(),m,0.0 if b.is_checkmate() else 0.5,None,None));break
        i=sf.analyse(b,chess.engine.Limit(nodes=100000))
        e,cp=ex(i,b.turn); rows.append((b.fen(),m,e,cp,i['pv'][0].uci()))
        if m is None: break
        b.push_uci(m)
    out.write(json.dumps({'a_white':x['a_white'],'start':x['start'],'moves':x['moves'],'rows':rows})+'\n'); out.flush()
sf.quit()
