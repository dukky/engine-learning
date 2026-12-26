# games.py: run 2 of LIMITS.md
import numpy as np, collections
rng=np.random.default_rng(2); sg=lambda s: 1/(1+np.exp(-np.clip(2*s,-8000,8000)/400)); B={}
for w in 'abcd':
    G=[l.split() for l in open(f'g.{w}.games')]; n=len(G); L=np.array([len(x)-4 for x in G]); r=np.array([int(x[2]) for x in G])
    nod=np.array([int(y.split(',')[3]) for x in G for y in x[4:]]); dep=np.array([int(y.split(',')[2]) for x in G for y in x[4:]])
    print(f"{w}: {n} games, searched plies {L.mean():.1f}+-{1.96*L.std()/n**.5:.1f} median {np.median(L):.0f}, draws {100*(r==0).mean():.1f}%+-{196*((r==0).mean()*(r!=0).mean()/n)**.5:.1f}, white {100*(r>0).mean():.1f}% black {100*(r<0).mean():.1f}%, nodes {nod.mean():.0f} (sd {nod.std():.0f}), depth {dep.mean():.2f}, ends {dict(collections.Counter(x[3] for x in G).most_common())}")
    J={}; 
    for l in open(f'j.{w}.walk'):
        v=list(map(int,l.split())); J[v[0],v[1]]=v
    pg=[]
    for x in G[:300]:
        g=int(x[0]); k=len(x)-4; st=int(x[1]); s=np.array([J[g,i][3] for i in range(k)]); v=sg(s); d=v[:-1]-(1-v[1:])
        kp=np.array([not J[g,i][6] and not J[g,i][7] and abs(s[i])<29000 for i in range(k)]); wh=np.array([1 if (st+i)%2==0 else -1 for i in range(k)])
        res=(1+int(x[2])*wh)/2; pg.append((k-1,(d>=.1).sum(),(d>=.2).sum(),np.clip(d,0,None).sum(),kp.sum(),((res-v)**2*kp).sum(),kp.sum()/max(1,sum(int(y.split(',')[3]) for y in x[4:]))*1e6))
    B[w]=np.array(pg)
S=[rng.integers(0,300,300) for _ in range(3000)]
def show(name,num,den,f):
    for w in 'abcd':
        q=lambda s,x: f*B[x][s,num].sum()/B[x][s,den].sum(); a=np.arange(300); z=[q(s,w)-q(s,'a') for s in S]
        print(f"  {w} {name}: {q(a,w):.3f}"+('' if w=='a' else f", against a {q(a,w)-q(a,'a'):+.3f} ({np.percentile(z,2.5):+.3f} to {np.percentile(z,97.5):+.3f})"))
show('blunders a 100 moves',1,0,100); show('big ones',2,0,100); show('expected result given away a 100 moves',3,0,100); show('mean square result against reference',5,4,1)
for w in 'abcd': print(f"  {w} kept positions a million nodes: {B[w][:,6].mean():.1f} (judged games, reference's filter)")
