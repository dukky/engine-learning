# nodes to reach a depth, with and without help, on many positions. ttd.py first last nodes threads name opts...
import subprocess,sys,math,random
from concurrent.futures import ThreadPoolExecutor
A,B,N,T=map(int,sys.argv[1:5]); arms={}
for a in sys.argv[5:]:
    n,_,o=a.partition(':'); arms[n]=o.split(',') if o else []
P=[l.split() for l in open('pos.txt')]
def run(i,opts,n):
    s='setoption name Hash value 256\n'+''.join(f'setoption name {o.split("=")[0]} value {o.split("=")[1]}\n' for o in opts)+f'position startpos moves {" ".join(P[i][2:])}\ngo nodes {n}\nquit\n'
    r=subprocess.run(['nice','-n','15','./rdh3'],input=s,capture_output=True,text=True).stdout
    d={};h=''
    for l in r.splitlines():
        t=l.split()
        if l.startswith('info depth'): d[int(t[2])]=(int(t[t.index('nodes')+1]))
        if 'string help' in l: h=l
    return d,h
def one(i):
    base,_=run(i,[],N); out={}
    D=max(base)
    for n,o in arms.items():
        d,h=run(i,o+['HelpLog=1'],int(N*3)) if False else run(i,o+['HelpLog=1'],N)
        # compare at the deepest depth both completed
        c=max(set(base)&set(d)); out[n]=(math.log(base[c]/d[c]),max(d)-D,h)
    return out
with ThreadPoolExecutor(T) as ex: R=list(ex.map(one,range(A,B)))
for n in arms:
    x=[r[n][0] for r in R]; m=sum(x)/len(x); b=sorted(sum(random.choice(x) for _ in x)/len(x) for _ in range(4000))
    a=[int(r[n][2].split()[4]) for r in R]; u=[int(r[n][2].split()[6]) for r in R]
    print(f'{n}: {math.exp(m):.3f}x [{math.exp(b[100]):.3f}, {math.exp(b[3899]):.3f}] depth {sum(r[n][1] for r in R)/len(R):+.2f} asked {sum(a)/len(a):.0f} used {sum(u)/len(u):.0f} n={len(x)}',flush=True)
