"""Reads the runs and judges the arms (README, "Fixed on 25 December")."""
import sys,math,collections,os
import numpy as np
D=sys.argv[1] if len(sys.argv)>1 else 'data'
rng=np.random.default_rng(5)
pos={}
for l in open(D+'/pos.txt'):
    w=l.split(' ',2);pos[int(w[0])]=int(w[1])
C=collections.OrderedDict()   # position -> moves in the search's order
own={}
for l in open(D+'/c.txt'):
    w=l.split();i=int(w[1]);C.setdefault(i,[]).append(w[2]);own[i,w[2]]=int(w[3])
MARKS=[1,2,4,6,8,12,16,24,32,48,64,96,128]
def read(name):
    g=collections.defaultdict(list)
    p=f'{D}/{name}.txt'
    if os.path.exists(p):
        for l in open(p):
            if l[0]!='g': continue
            a,b=l.split('|');w=a.split()
            g[int(w[1]),w[2]].append((int(w[4]),int(w[5]),int(w[6]),[int(x) for x in b.split()]))
    return g
def scores(name):
    s={}
    p=f'{D}/{name}.txt'
    if os.path.exists(p):
        for l in open(p):
            w=l.split()
            if w[0]=='best': s[int(w[1]),w[2]]=int(w[3])
    return s
long=read('long')
R={k:np.array([x[0]/2 if x[0]>=0 else .5 for x in v]) for k,v in long.items()}
ids=[i for i in C if all(len(R.get((i,m),()))>=10 for m in C[i])]
ref={k:v.mean() for k,v in R.items()}
var={k:v.var(ddof=1)/len(v) for k,v in R.items()}
# expected result of a score: logistic, fitted on the long games' own first scores
def fit(x,y):
    a,b=0.,.005
    for _ in range(50):
        p=1/(1+np.exp(-(a+b*x)));w=p*(1-p)+1e-9
        H=np.array([[w.sum(),(w*x).sum()],[(w*x).sum(),(w*x*x).sum()]]);d=np.linalg.solve(H,[(y-p).sum(),((y-p)*x).sum()])
        a+=d[0];b+=d[1]
    return b
B=fit(np.array([own[k] for k in ref if k in own],float),np.array([ref[k] for k in ref if k in own]))
def P(cp): return 1/(1+np.exp(-B*np.asarray(cp,float)))
def cut(g,ply):
    """mean of a game's result, or of its score at `ply` moves of the game proper if it lasted longer"""
    out={}
    for k,v in g.items():
        x=[]
        for r,n,_,m in v:
            if ply and len(m)>MARKS.index(ply): x.append(float(P(m[MARKS.index(ply)])))
            elif r>=0: x.append(r/2)
            elif m: x.append(float(P(m[-1])))
        out[k]=np.array(x)
    return out
raw={}
for n in ('q100','q300','q300b','q1000'):
    g=read(n)
    if g:
        for c in (0,4,8,16,24,32,48,64): raw[f'{n}@{c or "end"}']=cut(g,c)
for n in ('leaf2k','vary2k','leaf24k','vary24k','leaf2b','leaf24b'):
    g=read(n)
    if g: raw[n]=cut(g,1)
raw={n:v for n,v in raw.items() if all((i,m) in v for i in ids for m in C[i])}
A={n:{k:x.mean() for k,x in v.items()} for n,v in raw.items()}
def diffs(i,f):
    v=np.array([f[i,m] for m in C[i]],float);return v-v.mean()
def pairs(I,f): return np.concatenate([diffs(i,f) for i in I])
def wls(I,fs,r=ref):
    X=np.stack([pairs(I,f) for f in fs],1);y=pairs(I,r);return np.linalg.lstsq(X,y,rcond=None)[0]
def gain(I,score,r=ref,base=0):
    """gain over the search's first move, for each position"""
    return np.array([r[i,C[i][int(np.argmax(score(i)))]]-r[i,C[i][base]] for i in I])
def ci(x): 
    b=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(4000)];return np.percentile(b,2.5),np.percentile(b,97.5)
def show(name,x,extra=''): 
    lo,hi=ci(x);print(f'{name:26s} {1000*x.mean():+6.1f} [{1000*lo:+6.1f}, {1000*hi:+6.1f}]  sd {x.std():.3f} {extra}')
def slope(I,f,r=ref,ctl=own):
    """b with its t, resampled over positions, beside the search's own score; arm in units of its own spread"""
    sd=pairs(I,f).std() or 1;g={k:v/sd for k,v in f.items()}
    b=wls(I,[ctl,g],r)[1];bs=[wls([I[j] for j in rng.integers(0,len(I),len(I))],[ctl,g],r)[1] for _ in range(300)]
    return b,np.std(bs)
def cross(I,arms,r=ref,ctl=own):
    """best arm and weights on one half, judged on the other, both ways"""
    H=[[i for i in I if i%2==h] for h in (0,1)];out={};pick=[]
    for h in (0,1):
        F,T=H[h],H[1-h];best=None
        for n in arms:
            a,b=wls(F,[ctl,A[n]],r) if n else (1,0)
            s=lambda i,n=n,a=a,b=b: a*diffs(i,ctl)+b*diffs(i,A[n])
            v=gain(F,s,r).mean()
            if best is None or v>best[0]: best=(v,n,a,b,s)
        pick.append((best[1],round(best[2]*1000,3),round(best[3],3)))
        for i,x in zip(T,gain(T,best[4],r)): out[i]=x
    return np.array([out[i] for i in I]),pick
if __name__=='__main__':
    n=[len(R[i,m]) for i in ids for m in C[i]]
    print(f'{len(ids)} positions, {len(n)} candidates, {np.mean(n):.0f} long games each; {sum(pos[i]>=46 for i in ids)} full board; result = 1/(1+exp(-{B:.4f} x cp))')
    print(f'reference: error of a candidate {np.sqrt(np.mean([var[i,m] for i in ids for m in C[i]])):.3f}, spread of candidates within a position {pairs(ids,ref).std():.3f}')
    tv=np.mean([np.var([ref[i,m] for m in C[i]],ddof=1)-np.mean([var[i,m] for m in C[i]]) for i in ids]);print(f'true spread within a position (sd) {math.copysign(math.sqrt(abs(tv)),tv):.4f}')
    own10=scores('own10');x={}
    print('\ncontrols, gain over the first move in 1/1000 of a point')
    for name in ('x1','x2','x4'):
        s=scores(name)
        if s: 
            ch={i:m for i,m in s}
            J=[i for i in ids if i in ch];x[name]=np.array([ref[i,ch[i]]-ref[i,C[i][0]] for i in J]);show(name,x[name],f'changed {np.mean([ch[i]!=C[i][0] for i in J]):.2f}')
    if 'x1' in x and 'x4' in x and len(x['x4'])==len(x['x1']): show('x2 - x1',x['x2']-x['x1']);show('x4 - x1',x['x4']-x['x1'])
    have=own10 and all((i,m) in own10 for i in ids for m in C[i])
    if have:
        show('10 s search',gain(ids,lambda i:diffs(i,own10)))
        deep={k:float(P(v)) for k,v in own10.items()}
        print('own score, 10 s score: b, error (z)',[f'{b/e:.1f}' for b,e in [slope(ids,own10)]])
    show('best by reference itself',np.array([max(ref[i,m] for m in C[i])-ref[i,C[i][0]] for i in ids]),'(biased by its noise)')
    print('\nevery arm: rounds of noise, slope beside own score (z), gain with weights from the other half; judged by long games | by the 10 s search')
    for a in A:
        e=math.sqrt(np.mean([raw[a][i,m].var(ddof=1)/len(raw[a][i,m]) for i in ids for m in C[i]]))
        b,s=slope(ids,A[a]);g,_=cross(ids,[a]);t=f'games {len(raw[a][ids[0],C[ids[0]][0]])} noise {e:.4f} spread {pairs(ids,A[a]).std():.4f} z {b/s:+.1f}'
        if have:
            b2,s2=slope(ids,A[a],deep);g2,_=cross(ids,[a],deep);b3,s3=slope(ids,A[a],ref,own10);t+=f' | deep z {b2/s2:+.1f} gain {1000*g2.mean():+.1f} [{1000*ci(g2)[0]:+.1f}, {1000*ci(g2)[1]:+.1f}] | beside 10 s score z {b3/s3:+.1f}'
        show(a,g,t)
