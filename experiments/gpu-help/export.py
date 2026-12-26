import sys; sys.argv=['net.py','B']
src=open('net.py').read().split("D=load(sys.argv[1])")[0]; exec(src)
D=load('B'); F=feats(D); y=D[:,2]; w=D[:,1]
def out(k):
    X=F[k]; m=X[:,1:].mean(0); sd=X[:,1:].std(0)+1e-9; b=fit(np.column_stack([X[:,0],(X[:,1:]-m)/sd]),y,w)
    raw=np.concatenate([[b[0]-(b[1:]*m/sd).sum()],b[1:]/sd]); s=X@raw
    neg=y==0; o=np.argsort(-s[neg]); cw=np.cumsum(w[neg][o])/w[neg].sum(); T=[s[neg][o][np.searchsorted(cw,f)] for f in (.003,.01)]
    print(k,len(raw),'lines',T,'found',[(s[~neg]>t).mean() for t in T]); return raw,T,s
a,Ta,sa=out('all+net'); b,Tb,sb=out('all the search has')
with open('model.txt','w') as f:
    for r,T in ((a,Ta),(b,Tb)): f.write(' '.join('%.9g'%x for x in list(T)+list(r))+'\n')
np.save('chk.npy',np.column_stack([sa,sb]))
