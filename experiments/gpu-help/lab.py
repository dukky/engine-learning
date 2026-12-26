# Labelled late quiets: all wrongly reduced ones, one in 20 of the others (weight 20). lab.py first last threads out
import subprocess,sys,random
from concurrent.futures import ThreadPoolExecutor
P=[l.split() for l in open('pos.txt')]; A,B,T=map(int,sys.argv[1:4])
def one(i):
    r=subprocess.run(['nice','-n','15','./rdlab'],input=f'setoption name Hash value 256\nsetoption name HelpMinDepth value 64\nsetoption name HelpLabel value 1000\nposition startpos moves {" ".join(P[i][2:])}\ngo nodes 2750000\nquit\n',capture_output=True,text=True).stderr
    g=random.Random(i); out=[]
    for l in r.splitlines():
        if not l.startswith('Q|'): continue
        w=int(l.split('|')[5])>0
        if w or g.random()<.05: out.append(f'{i}|{1 if w else 20}|{l[2:]}')
    return out
with ThreadPoolExecutor(T) as ex, open(sys.argv[4],'w') as f:
    for o in ex.map(one,range(A,B)): f.write('\n'.join(o)+'\n')
