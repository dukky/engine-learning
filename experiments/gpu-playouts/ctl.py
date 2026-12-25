from an import *
deep={k:float(P(v)) for k,v in scores('own10').items()}
print('share of the spread of long games: split halves')
h=[{k:R[k][s::2].mean() for k in R} for s in (0,1)]
print('corr of halves of long games',np.corrcoef(pairs(ids,h[0]),pairs(ids,h[1]))[0,1],'long v deep',np.corrcoef(pairs(ids,ref),pairs(ids,deep))[0,1],'deep spread',pairs(ids,deep).std())
E={n:scores(f'e{n}') for n in (25000,50000,100000,200000,400000,800000)};E={n:e for n,e in E.items() if e}
E[2750000]=own
print('choice by searches of each candidate alone, value of the chosen move by the 10 s search / by long games, over the choice at 100k')
b=100000
for n,e in E.items():
    x=np.array([deep[i,C[i][int(np.argmax(diffs(i,e)))]]-deep[i,C[i][int(np.argmax(diffs(i,E[b])))]] for i in ids]);y=np.array([ref[i,C[i][int(np.argmax(diffs(i,e)))]]-ref[i,C[i][int(np.argmax(diffs(i,E[b])))]] for i in ids])
    show(f'{n} deep',x);show(f'{n} long',y)
for name in ('x1','x2','x4'):
    ch={i:m for i,m in scores(name)};show(name+' over first move, deep',np.array([deep[i,ch[i]]-deep[i,C[i][0]] for i in ids]))
print('arms beside the 100k score, judged by the 10 s search')
def cross2(I,a,ctl,r):
    H=[[i for i in I if i%2==h] for h in (0,1)];out={}
    for h in (0,1):
        w=wls(H[h],[ctl,A[a]],r)
        for i in H[1-h]: out[i]=r[i,C[i][int(np.argmax(w[0]*diffs(i,ctl)+w[1]*diffs(i,A[a])))]]-r[i,C[i][int(np.argmax(diffs(i,ctl)))]]
    return np.array([out[i] for i in I]),w
for a in A:
    if '@' in a and a.split('@')[1] in ('4','24','48','64'): continue
    for n in (100000,400000):
        s,t=slope(ids,A[a],deep,E[n]);g,w=cross2(ids,a,E[n],deep);show(f'{a} beside {n}',g,f'z {s/t:+.1f} weights cp {w[0]*1e3:.2f}e-3 arm {w[1]:.3f}')
