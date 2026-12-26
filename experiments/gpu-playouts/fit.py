"""a, b and the lead for the repaired match, from off.sh's data."""
import sys,math
import numpy as np
D=sys.argv[1];rng=np.random.default_rng(3)
P=lambda c:1/(1+math.exp(-.0059*c))
J={(w[1],w[2]):P(int(w[3])) for w in map(str.split,open(D+'/r5m.txt')) if w[0]=='best'}
pos={}
for w in map(str.split,open(D+'/rc.txt')):
    pos.setdefault(w[1],[]).append((J.get((w[1],w[2])),int(w[3]),float(w[5])))
pos=[v for v in pos.values() if all(x[0] is not None for x in v)]
def rows(ps): return np.array([(r[0]-v[0][0],-1,-(v[0][1]-r[1]),r[2]-v[0][2]) for v in ps for r in v[1:]])
def fit(ps):
    r=rows(ps);return np.linalg.lstsq(r[:,1:],r[:,0],rcond=None)[0]
def gain(ps,w):
    o=[]
    for v in ps:
        s=[0]+[w[2]*(r[2]-v[0][2])-w[1]*(v[0][1]-r[1])-w[0] for r in v[1:]];k=int(np.argmax(s));o.append((v[k][0]-v[0][0],k!=0))
    return np.array(o,float)
w=fit(pos);bs=np.array([fit([pos[j] for j in rng.integers(0,len(pos),len(pos))]) for _ in range(500)])
r=rows(pos);print(len(pos),'positions with rivals,',len(r),'rivals; gap 0 in',np.mean(r[:,2]==0))
for n,x,s in zip(('lead','a','b'),w,bs.std(0)): print(f'{n} {x:.6f} +- {1.96*s:.6f}  z {x/s:.1f}')
g=gain(pos,w);print(f'changes {g[:,1].mean():.4f} of these positions, gain {1000*g[:,0].mean():+.3f} +- {1960*g[:,0].std()/math.sqrt(len(g)):.3f} thousandths (same data)')
H=[pos[::2],pos[1::2]];c=np.concatenate([gain(H[1-h],fit(H[h])) for h in (0,1)]);print(f'crossed halves: changes {c[:,1].mean():.4f}, gain {1000*c[:,0].mean():+.3f} +- {1960*c[:,0].std()/math.sqrt(len(c)):.3f}')
w0=w.copy();w0[2]=0;g=gain(pos,w0);print('without quick games changes',g[:,1].mean())
print('best rival better than own by the judge in',np.mean([max(x[0] for x in v[1:])>v[0][0] for v in pos]))
