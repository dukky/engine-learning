import sys,csv,numpy as np
rng=np.random.default_rng(1)
def load(which):
    fens,pol=(('fensA.txt','polA.txt') if which=='A' else ('fens.txt','pol.txt'))
    pr={}
    for f,l in zip(open(fens),open(pol)):
        d={k:float(v) for k,v in (x.split(':') for x in l.split())}
        v=np.array(list(d.values())); z=np.log(np.exp((v-v.max())/1.2).sum()); s=sorted(d.values(),reverse=True)
        pr[f.rstrip('\n')]=(d,v.max(),z,s)
    R=[]
    def add(root,w,y,ex,fen,mv,dep,red,idx,h,c,cut,pv,more=(0,)*6):
        d,mx,z,s=pr[fen]
        if mv not in d: miss[0]+=1; return
        lp=(d[mv]-mx)/1.2-z; rk=sum(x>d[mv] for x in s)+1
        o=[k for k in d if k!=mv]; dm=o[rng.integers(len(o))] if o else mv     # control: another move's values
        lpr=(d[dm]-mx)/1.2-z; rkr=sum(x>d[dm] for x in s)+1
        R.append((root,w,y,ex,dep,red,idx,h,c,cut,pv,lp,rk,len(d),lpr,rkr)+tuple(more))
    miss=[0]
    if which=='A':
        for r in csv.DictReader(open(sys.argv[2]),delimiter='\t'):
            K=list(r); 
            y=int(r['full_beats_alpha'])
            if y and int(r['reduced_beats_alpha']): continue
            add(int(r[K[0]]),1 if y else 40,y,int(r['full_score'])-int(r['alpha']),r[K[1]],r[K[2]],*[int(r[k]) for k in K[3:10]])
    else:
        import json
        for l in open('lab.txt'):
            if '|' not in l: continue
            i,w,fen,mv,dep,al,ex,ce,f=l.rstrip().split('|'); f=json.loads(f)
            add(int(i),int(w),int(int(ex)>0),int(ex),fen,mv,int(dep),f[0],f[1],f[2],f[3],f[4],f[5],(f[6],f[7],f[8],f[9],f[10],int(ce)))
    print('rows',len(R),'move not found',miss[0]); return np.array(R,float)
def auc(s,y,w):
    o=np.argsort(s,kind='stable'); s,y,w=s[o],y[o],w[o]
    _,g=np.unique(s,return_inverse=True); n=np.bincount(g,w*(1-y)); p=np.bincount(g,w*y); c=np.cumsum(n)-n
    return (p*(c+n/2)).sum()/(p.sum()*n.sum())
def fit(X,y,w):
    R=len(y)*w.mean()*1e-3 if len(sys.argv)>1 and sys.argv[1]=='B' else 1e-3
    R=min(R,50.)
    b=np.zeros(X.shape[1]); w=w/np.mean(w); w=np.where(y>0,w*(w*(1-y)).sum()/(w*y).sum(),w)
    for _ in range(25):
        p=1/(1+np.exp(-np.clip(X@b,-30,30))); W=w*p*(1-p)
        st=np.linalg.solve((X.T*W)@X+R*np.eye(len(b)),X.T@(w*(y-p))-R*b); b+=st
        if abs(st).max()<1e-7: break
    else: print('  fit not settled, last step',abs(st).max())
    return b
def feats(D):
    root,w,y,ex,dep,red,idx,h,c,cut,pv,lp,rk,n,lpr,rkr,imp,sa,tt,exm,chk,ca=D.T
    q=lambda F:np.column_stack([np.ones(len(D))]+F+[a*b for i,a in enumerate(F) for b in F[i:]])
    hh=[h/8192,c/8192]; H=hh+[np.log(idx),dep/8,red]; Hs=H+[cut,pv]
    P=[lp/3,np.log(rk)]; Pr=[lpr/3,np.log(rkr)]
    sg=lambda x:np.sign(x)*np.log1p(abs(x)/20)
    L=Hs+[imp,sg(sa),tt,exm,chk,sg(ca)*(1-chk),np.maximum(sg(ca),0)*(1-chk)]
    if ca.any(): return {'h':q(H),'net alone (p)':q(P),'h+net (hp)':q(H+P),'all the search has':q(L),'all+net':q(L+P),'all+net dealt':q(L+Pr)}
    return {'history alone':q(hh),'h':q(H),'h+node':q(Hs),'net alone (p)':q(P),'h+net (hp)':q(H+P),'h+node+net':q(Hs+P),'h+net dealt':q(H+Pr)}
def rc(s,y,w,i,fp):
    s,y,w=s[i],y[i],w[i]; neg=y==0; o=np.argsort(-s[neg]); cw=np.cumsum(w[neg][o])/w[neg].sum(); return (s[~neg]>s[neg][o][np.searchsorted(cw,fp)]).mean()
def run(D,name):
    root,w,y=D[:,0],D[:,1],D[:,2]; F=feats(D); S={}
    roots=np.unique(root); fold=dict(zip(roots,np.random.default_rng(3).permutation(len(roots))%5)); fo=np.array([fold[r] for r in root])
    for k,X in F.items():
        X=np.column_stack([X[:,0],(X[:,1:]-X[:,1:].mean(0))/(X[:,1:].std(0)+1e-9)]); s=np.zeros(len(D))
        for f in range(5): tr=fo!=f; s[~tr]=X[~tr]@fit(X[tr],y[tr],w[tr])
        S[k]=s
    def rec(s,fp):
        neg=y==0; o=np.argsort(-s[neg]); cw=np.cumsum(w[neg][o])/w[neg].sum(); t=s[neg][o][np.searchsorted(cw,fp)]; return (s[~neg]>t).mean()
    print(f'\n{name}: roots {len(roots)} wrong {int(y.sum())} right rows {int((y==0).sum())} share wrong {100*(w*y).sum()/w.sum():.2f}%')
    ix={r:np.flatnonzero(root==r) for r in roots}; B=[]
    for _ in range(200):
        c=np.bincount(rng.integers(len(roots),size=len(roots)),minlength=len(roots)); m=dict(zip(roots,c)); ww=w*np.array([m[r] for r in roots])[np.searchsorted(roots,root)]
        B.append({k:auc(s,y,ww) for k,s in S.items()})
    for k,s in S.items(): 
        q=np.percentile([b[k] for b in B],[2.5,97.5]); print(f'{k:16s} AUC {auc(s,y,w):.3f} [{q[0]:.3f}, {q[1]:.3f}]  finds at 0.3/1/2/5/10% false marks: '+' '.join(f'{100*rec(s,f):.0f}%' for f in (.003,.01,.02,.05,.1)))
    if 'all+net' in S:
        r=[]
        for _ in range(200):
            i=np.concatenate([ix[x] for x in rng.choice(roots,len(roots))]); r.append(tuple(rc(S[k],y,w,i,.003) for k in ('all+net','all the search has')))
        r=np.array(r); print('found at 0.3%, with net / without: ratio',np.round(np.percentile(r[:,0]/r[:,1],[2.5,50,97.5]),2))
    for a,b in (('all+net','all the search has'),('all+net dealt','all the search has')) if 'all+net' in S else (('net alone (p)','history alone'),('h+net (hp)','h'),('h+node+net','h+node'),('h+net dealt','h')):
        d=[x[a]-x[b] for x in B]; print(f'{a} - {b}: {auc(S[a],y,w)-auc(S[b],y,w):+.3f} [{np.percentile(d,2.5):+.3f}, {np.percentile(d,97.5):+.3f}]')
D=load(sys.argv[1]); run(D,'all'); E=D[(D[:,2]==0)|(D[:,3]>=30)]; run(E,'wrong by 30 cp or more')
