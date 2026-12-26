# Second opinion: is the MCTS (or a plain second search) right where the 1-second search is wrong?
import subprocess,sys,json,os
from concurrent.futures import ThreadPoolExecutor
A,B,T=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]); OUT=sys.argv[4]
RD='./rdh'; N1=2_750_000; NJ=27_500_000; SIMS=233_000
def run(cmd,inp,want):
    p=subprocess.Popen(['nice','-n','10']+cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
    p.stdin.write(inp);p.stdin.flush();res=[];last=None
    for l in p.stdout:
        if l.startswith('info depth') and ' score ' in l: last=l
        if l.startswith('bestmove'):
            res.append((l.split()[1],last))
            if len(res)==want: break
    p.stdin.write('quit\n');p.stdin.close();p.wait();return res
def sc(l):
    t=l.split();i=t.index('score')
    return int(t[i+2]) if t[i+1]=='cp' else (30000 if int(t[i+2])>0 else -30000)
def rd(mv,n,extra='',opts=''):
    m,l=run([RD],f'setoption name Hash value 256\n{opts}position startpos moves {mv}\ngo nodes {n}{extra}\n',1)[0]
    return m,sc(l)
def one(i):
    mv=' '.join(P[i][2:])
    a,sa=rd(mv,N1)
    # same size, other hash size and a few changed constants: a second search of the same kind
    b,sb=rd(mv,N1,'','setoption name LmrTableDiv value 2050\nsetoption name RfpDeepStep value 100\nsetoption name AspirationWindow value 25\n')
    m,l=run(['m/mcts.sh'],f'uci\nposition startpos moves {mv}\ngo nodes {SIMS}\n',1)[0]
    J={}
    j,sj=rd(mv,NJ)
    for x in {a,b,m}: J[x]=rd(mv,NJ,f' searchmoves {x}')[1]
    return json.dumps(dict(i=i,a=a,sa=sa,b=b,sb=sb,m=m,sm=sc(l),j=j,sj=sj,J=J))
P=[l.split() for l in open('pos.txt')]
done={json.loads(l)['i'] for l in open(OUT)} if os.path.exists(OUT) else set()
with ThreadPoolExecutor(T) as ex, open(OUT,'a') as f:
    for r in ex.map(one,[i for i in range(A,B) if i not in done]): f.write(r+'\n');f.flush()
