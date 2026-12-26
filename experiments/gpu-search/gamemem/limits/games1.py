import numpy as np, collections,glob
R={}
for w in 'abcd':
    G=[l.split() for f in glob.glob(f'bk/g.{w}.*.games') for l in open(f)]; G.sort(key=lambda x:int(x[0])); n=len(G); assert n==2000
    L=np.array([len(x)-4 for x in G]); r=np.array([int(x[2]) for x in G]); y=[x.split(',') for g in G for x in g[4:]]; nod=np.array([int(v[3]) for v in y]); dep=np.array([int(v[2]) for v in y]); R[w]=(L,r==0)
    c=collections.Counter(x[3] for x in G)
    print(f"{w}: moves searched a game {L.mean():.1f}, draws {100*(r==0).mean():.1f}%, W/L {100*(r>0).mean():.1f}/{100*(r<0).mean():.1f}, nodes {nod.mean():.0f} median {np.median(nod):.0f} p10-p90 {np.percentile(nod,10):.0f}-{np.percentile(nod,90):.0f}, depth {dep.mean():.2f};",' '.join(f'{k} {100*v/n:.1f}%' for k,v in c.most_common()))
    if w!='a':
        d=L-R['a'][0]; e=R[w][1].astype(float)-R['a'][1]; print(f"   against a, same openings: length {d.mean():+.1f} +-{1.96*d.std()/n**.5:.1f}, draws {100*e.mean():+.1f} +-{196*e.std()/n**.5:.1f} points")
