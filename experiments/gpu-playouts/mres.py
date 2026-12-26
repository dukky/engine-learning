import sys,math,os
elo=lambda s:-400*math.log10(1/min(max(s,.002),.998)-1)
D=sys.argv[1]
r={}
for n in ('mdouble','mquick','msmall','mshuf','mlight'):
    p=f'{D}/{n}.txt'
    if not os.path.exists(p): continue
    r[n]={int(w[1]):(int(w[2])+int(w[3]))/4 for w in map(str.split,open(p)) if w[0]=='m'};v=list(r[n].values());k=len(v)
    if k<3: continue
    m=sum(v)/k;s=math.sqrt(sum((x-m)**2 for x in v)/(k-1)/k)
    print(f'{n:8s} {k:5d} pairs, score {m:.4f}, Elo {elo(m):+.1f} [{elo(m-1.96*s):+.1f}, {elo(m+1.96*s):+.1f}]')
if 'mshuf' in r and 'mquick' in r:
    d=[r['mquick'][i]-r['mshuf'][i] for i in r['mshuf'] if i in r['mquick']];k=len(d)
    if k>2:
        m=sum(d)/k;s=math.sqrt(sum((x-m)**2 for x in d)/(k-1)/k);print(f'quick minus shuffled, same openings: {k} pairs {m/.00144:+.1f} Elo +-{1.96*s/.00144:.1f}')
