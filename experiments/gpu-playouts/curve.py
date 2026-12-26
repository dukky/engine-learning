import sys;from fit import *
print('exploratory: b fixed, a and lead fitted again; judged by the 5 M search')
r=rows(pos)
for b in (.0131,.03,.05,.1):
    w=np.append(np.linalg.lstsq(r[:,1:3],r[:,0]-b*r[:,3],rcond=None)[0],b);g=gain(pos,w)
    q=pos;d=[]
    for _ in range(200): # quick values dealt at random within a position
        s=[[(x[0],x[1],v[k][2]) for x,k in zip(v,rng.permutation(len(v)))] for v in pos];d.append(gain(s,w)[:,0].mean())
    print(f'b {b}: changes {g[:,1].mean():.3f}, gain {1000*g[:,0].mean():+.2f} +- {1960*g[:,0].std()/math.sqrt(len(g)):.2f}, shuffled {1000*np.mean(d):+.2f}')
one=np.corrcoef(r[:,3],r[:,0])[0,1];print('correlation of quick difference with the judge',round(one,3),' of the score gap',round(np.corrcoef(r[:,2],r[:,0])[0,1],3),' spread of quick differences',round(r[:,3].std(),3),' of the judge',round(r[:,0].std(),4))
best=np.mean([max(0,max(x[0] for x in v[1:])-v[0][0]) for v in pos]);print('a perfect choice would gain',round(1000*best,2))
