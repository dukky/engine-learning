"""The two tests fixed beforehand (1 s, 10 s), their shuffled controls, full boards apart, noise by games, thinking longer."""
from an import *
import os
NEW=not os.environ.get('OLD')
S1=['q100@8','q100@16','leaf2k','vary2k']+['leaf2b']*NEW;S10=['q100@end','q100@16','q100@32','q100@64','q300@16','q300@32','q300@48','q300@end','leaf2k','leaf24k','vary2k','vary24k']+['leaf2b','leaf24b','q300b@16','q300b@32','q300b@48','q300b@end']*NEW
S1=[a for a in S1 if a in A];S10=[a for a in S10 if a in A]
own10=scores('own10');have=own10 and all((i,m) in own10 for i in ids for m in C[i])
deep={k:float(P(v)) for k,v in own10.items()} if have else None
def base10(I,r=ref): return gain(I,lambda i:diffs(i,own10),r)
def shuffled(arms,I,ctl,r=ref,times=100):
    """every position gets the values of another with as many candidates"""
    global A
    keep=A;out=[]
    for _ in range(times):
        B2={a:{} for a in arms}
        for n in (2,3):
            J=[i for i in I if len(C[i])==n];Q=rng.permutation(J)
            for i,j in zip(J,Q):
                for a in arms:
                    for m,k in zip(C[i],C[j]): B2[a][i,m]=keep[a][j,k]
        import an;an.A=B2
        x,_=cross(I,arms,r,ctl);out.append(x.mean())
    import an;an.A=keep
    return np.array(out)
def test(name,arms,ctl,r=ref,minus=None):
    for lab,I in (('all',ids),('full board',[i for i in ids if pos[i]>=46]),('fewer pieces',[i for i in ids if pos[i]<46])):
        x,pick=cross(I,arms,r,ctl)
        if minus is not None: x=x-minus(I)
        show(f'{name}, {lab}',x,f'n {len(I)} picked {pick}')
        if lab=='all':
            agree=[];was=[]
            for i,g in zip(I,x):
                v=sorted(((r[i,m],m) for m in C[i]),reverse=True)
                d=v[0][0]-v[1][0]
                if d<=0 or (r is ref and d<2*math.sqrt(var[i,v[0][1]]+var[i,v[1][1]])): continue  # ties (all games drawn) tell nothing
                b=C[i][0] if minus is None else C[i][int(np.argmax(diffs(i,own10)))]
                top=v[0][0];now=r[i,b]+g;was.append(b==v[0][1]);agree.append((abs(now-top)<1e-9)-1.*(b==v[0][1]))
            a=np.array(agree,float);show('   agreement (x1000)',a,f'positions that count {len(a)}, the search alone agrees in {np.mean(was):.2f}')
    s=shuffled(arms,ids,ctl,r)
    if minus is not None: s=s-minus(ids).mean()
    print(f'   shuffled between positions: mean {1000*s.mean():+.1f}, 95% of {len(s)} between {1000*np.percentile(s,2.5):+.1f} and {1000*np.percentile(s,97.5):+.1f}')
print('\n== TEST 1 s: own scores of 2.75 M nodes');test('1 s',S1,own)
if have:
    test('1 s, judged by 10 s search',S1,own,deep)
    print('\n== TEST 10 s: own scores of 27.5 M nodes, gain over that search\'s choice');test('10 s',S10,own10,ref,base10)
print('\n== noise of a candidate\'s value by number of games, and what stays')
for a in ('q100@16','q100@end','q300@end','q300b@end','q1000@end','leaf2k','leaf24k','leaf2b','leaf24b','vary2k','vary24k'):
    if a not in raw: continue
    t=[];N=min(len(raw[a][i,m]) for i in ids for m in C[i])
    for n in (10,25,50,100,200,400,750):
        if 2*n>N: break
        d=[raw[a][i,m][:n].mean()-raw[a][i,m][n:2*n].mean() for i in ids for m in C[i]];t.append(f'{n}: {np.std(d)/math.sqrt(2):.4f}')
    # error against the reference: variance of the difference within positions, less both noises
    d=np.concatenate([diffs(i,A[a])-diffs(i,ref) for i in ids]);f=np.mean([(len(C[i])-1)/len(C[i]) for i in ids])
    nn=np.mean([raw[a][i,m].var(ddof=1)/len(raw[a][i,m])+var[i,m] for i in ids for m in C[i]])
    cor=np.corrcoef(pairs(ids,A[a]),pairs(ids,ref))[0,1]
    print(f'{a:10s}',', '.join(t),f'| systematic error {math.sqrt(max(0,(d**2).mean()-nn*f)):.4f}, correlation with the reference {cor:+.2f}')
if have:
    print('\n== when to think longer: gain of the 10 s search over the 1 s one, in halves of the positions')
    g=base10(ids);gd=base10(ids,deep)
    gap={i:own[i,C[i][0]]-own[i,C[i][1]] for i in ids}
    sig={'small own gap':{i:-gap[i] for i in ids}}
    for a in ('q100@16','leaf2k','vary2k','q300@end','leaf24k','vary24k'):
        if a in A: sig[a+' prefers another']={i:max(A[a][i,m] for m in C[i][1:])-A[a][i,C[i][0]] for i in ids}
    for a in ('vary2k','vary24k'):
        if a in raw: sig[a+' spread']={i:max(raw[a][i,m].std() for m in C[i]) for i in ids}
    for n,s in sig.items():
        v=np.array([s[i] for i in ids]);h=v>np.median(v)
        d=np.where(h,1,-1);z=lambda g:(g[h].mean()-g[~h].mean(),math.sqrt(g[h].var()/h.sum()+g[~h].var()/(~h).sum()))
        (a,b),(c,e)=z(g),z(gd);print(f'{n:26s} flagged minus others: long games {1000*a:+.1f} +-{1960*b:.1f}, 10 s search {1000*c:+.1f} +-{1960*e:.1f}')
