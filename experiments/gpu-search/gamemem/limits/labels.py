# labels.py: run 1 of LIMITS.md. Files: a.games c.games, <src>.<way>.walk, <src>.ref.walk
import math, sys, random
import numpy as np
W=['a','b','c','d']; Y=['a2500','a','a7500','a10000','a20000']
sg=lambda s: 1/(1+np.exp(-np.clip(2*s,-8000,8000)/400))
def load(p):
    d=np.loadtxt(p,dtype=np.int64); return {(r[0],r[1]):r[2:] for r in d}   # move score depth nodes check noisy
def keep(r): return not r[4] and not r[5] and abs(r[1])<29000
R=[]
for src in 'ac':
    ref=load(f'{src}.ref.walk'); w={k:load(f'{src}.{k}.walk') for k in dict.fromkeys(W+Y)}
    for k,r in ref.items(): R.append((src,k[0],r,{x:w[x][k] for x in w}))
print(len(R),'reference positions')
rng=np.random.default_rng(1)
g=np.array([ (0 if s=='a' else 1000000)+k for s,k,_,_ in R]); srcs=np.array([s for s,_,_,_ in R])
rs=np.array([r[1] for _,_,r,_ in R]); err={x:sg(np.array([q[x][1] for *_,q in R]))-sg(rs) for x in dict.fromkeys(W+Y)}
kept={x:np.array([keep(q[x]) for *_,q in R]) for x in err}; nodes={x:np.array([q[x][3] for *_,q in R]) for x in err}
common=np.all([kept[x] for x in W],0); tact=np.array([bool(r[4] or r[5]) for _,_,r,_ in R])
ids=np.unique(g); gi=np.searchsorted(ids,g)
def boot(x,y,m,n=2000):   # ratio of mean squares minus 1, resampling games
    a=np.bincount(gi[m],err[x][m]**2,len(ids)); b=np.bincount(gi[m],err[y][m]**2,len(ids))
    q=[]
    for _ in range(n):
        s=rng.integers(0,len(ids),len(ids)); q.append(a[s].sum()/b[s].sum()-1)
    return a.sum()/b.sum()-1, *np.percentile(q,[2.5,97.5])
for name,m in (('kept by all four',common),("  a's games",common&(srcs=='a')),("  c's games",common&(srcs=='c')),('all positions',np.ones(len(R),bool)),('tactical',tact)):
    print(f'\n{name}: {m.sum()}')
    for x in W:
        e=err[x][m]; big=m&(np.abs(rs)*2>100); wrong=np.mean(np.sign(np.array([q[x][1] for *_,q in R])[big])*np.sign(rs[big])<0)
        t='' if x=='a' else ' against a %+.1f%% (%+.1f to %+.1f)'%tuple(100*v for v in boot(x,'a',m))
        print(f'  {x}: mean square {1e4*np.mean(e**2):6.2f}e-4 bias {np.mean(e):+.4f} beyond 0.10 {100*np.mean(abs(e)>.1):5.2f}% wrong side {100*wrong:5.2f}% nodes {nodes[x][m].mean():6.0f}{t}')
print('\nshare kept:',{x:round(float(kept[x].mean()),4) for x in W})
print('\nerror by fifths of nodes spent (kept by all four)')
for x in W:
    o=np.argsort(nodes[x][common],kind='stable'); e=err[x][common][o]**2; n=nodes[x][common][o]
    print(' ',x,' '.join(f'{b.mean():.0f}:{1e4*a.mean():.1f}' for a,b in zip(np.array_split(e,5),np.array_split(n,5))))
lx=[math.log(nodes[y][common].mean()) for y in Y]; ly=[math.log(np.mean(err[y][common]**2)) for y in Y]; k,c=np.polyfit(lx,ly,1)
print('\nyardstick a:',' '.join(f'{math.exp(u):.0f}:{1e4*math.exp(v):.2f}' for u,v in zip(lx,ly)),f'slope {k:.3f}')
for x in 'bcd': print(f'  {x} is like a at {math.exp((math.log(np.mean(err[x][common]**2))-c)/k):.0f} nodes (line; a itself reads {math.exp((ly[1]-c)/k):.0f})')
print('\ncorrelation of size of error with nodes spent:',{x:round(float(np.corrcoef(np.abs(err[x][common]),np.log(nodes[x][common]))[0,1]),3) for x in W})
