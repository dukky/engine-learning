"""Move-quality suite.
  suite.py make N            sample N positions (MCTS side to move, random ply) from the p1-v2 games
  suite.py run NAME BIN NODES [K=V ...]   play the suite, moves to suite/NAME.json
  suite.py judge             Stockfish (black box) expected score after every move any variant chose
  suite.py cmp A B [...]     paired mean expected-score loss, B..: difference to A with 95% interval
"""
import json,glob,sys,os,random,subprocess,math,time,chess,chess.engine
S=os.environ.get('MCTS_WORK','./'); N=S+'el/experiments/t80-bootstrap/nets/'
os.makedirs('suite',exist_ok=True); cmd=sys.argv[1]
def load(f,d): 
    try: return json.load(open(f))
    except FileNotFoundError: return d
if cmd=='make':
    g=[json.loads(l) for f in sorted(glob.glob(S+'ci-50977175763/*/*.jsonl')) for l in open(f)]
    r=random.Random(22); pos=[]
    val={'p':1,'n':3,'b':3,'r':5,'q':9,'k':0}
    for i in range(10*int(sys.argv[2])):
        x=r.choice(g); k=r.randrange(len(x['moves']))
        b=chess.Board() if x['start']=='startpos' else chess.Board(x['start'][4:])
        for m in x['moves'][:k]: b.push_uci(m)
        if (b.turn==chess.WHITE)!=x['a_white'] or b.legal_moves.count()<5 or b.halfmove_clock>20: continue
        mat=sum((1 if p.color==b.turn else -1)*val[p.symbol().lower()] for p in b.piece_map().values())
        if abs(mat)>4 or sum(val[p.symbol().lower()] for p in b.piece_map().values())<16: continue
        pos.append(b.fen())
        if len(pos)==int(sys.argv[2]): break
    json.dump(pos,open('suite/pos.json','w')); print(len(pos))
elif cmd=='run':
    name,binp,nodes=sys.argv[2:5]; ex=dict(a.split('=',1) for a in sys.argv[5:])
    pos=load('suite/pos.json',None)
    pos=pos[:int(os.environ.get('SUITE_N','1000'))]
    env=dict(os.environ,MCTS_NET=N+'p1.mcn',MCTS_VNET=N+'v1.mcn',MCTS_QMODE='1',MCTS_ROOTPUCT='1',**ex)
    p=subprocess.Popen([binp],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1,env=env)
    out=[];t0=time.process_time();ms=0
    for f in pos:
        p.stdin.write(f'ucinewgame\nposition fen {f}\ngo nodes {nodes}\n')
        while True:
            l=p.stdout.readline()
            if ' time ' in l and l.startswith('info'): ms+=int(l.split(' time ')[1].split()[0])
            if l.startswith('bestmove'): out.append(l.split()[1]); break
    p.stdin.write('quit\n'); p.wait(); json.dump(out,open(f'suite/{name}.json','w')); print(name,'search ms',ms)
elif cmd=='judge':
    pos=load('suite/pos.json',None); sh,ns=(int(x) for x in sys.argv[2].split('/')); JF=f'suite/judge.{sh}.json'; J=load(JF,{}); t0=time.time()
    sf=chess.engine.SimpleEngine.popen_uci('stockfish'); sf.configure({'Threads':1,'Hash':64})
    need={}
    for f in glob.glob('suite/*.json'):
        if 'pos' in f or 'judge' in f: continue
        for fen,m in zip(pos,load(f,[])): need.setdefault(fen,set()).add(m)
    for n,(fen,ms) in enumerate(list(need.items())[sh::ns]):
        if time.time()-t0>1100: break
        b=chess.Board(fen); d=J.setdefault(fen,{})
        if len(ms|set(d))<2: continue   # every variant agrees: no information
        for m in ms:
            if m in d: continue
            b.push_uci(m)
            if b.is_checkmate(): e=1.0
            elif b.is_game_over(): e=0.5
            else:
                i=sf.analyse(b,chess.engine.Limit(nodes=400000)); e=1-i['score'].pov(b.turn).wdl(model='sf').expectation()
            b.pop(); d[m]=e
        if n%100==0: json.dump(J,open(JF,'w'))
    json.dump(J,open(JF,'w')); sf.quit()
elif cmd=='cmp':
    pos=load('suite/pos.json',None); J={}
    for f in glob.glob('suite/judge.*.json'): J.update(load(f,{}))
    A=load(f'suite/{sys.argv[2]}.json',None)
    for nm in sys.argv[3:]:
        B=load(f'suite/{nm}.json',None); d=[]; 
        lo,hi=(int(x) for x in os.environ.get('RANGE','0,99999').split(','))
        for f,a,b in list(zip(pos,A,B))[lo:hi]:
            d.append(0.0 if a==b else J[f][b]-J[f][a])
        n=len(d); mu=sum(d)/n; sd=math.sqrt(sum((x-mu)**2 for x in d)/n/n)
        big=lambda s: sum(1 for x in d if s*x>0.15)
        print(f'{nm:18s} vs {sys.argv[2]}: moved {sum(x!=y for x,y in zip(A,B))/n:.3f}  gain/move {1e3*mu:+.2f}e-3 [{1e3*(mu-1.96*sd):+.2f}, {1e3*(mu+1.96*sd):+.2f}]  big better {big(1)} worse {big(-1)}')
