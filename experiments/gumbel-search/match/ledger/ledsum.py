import json,sys,collections
R=[json.loads(l) for f in sys.argv[1:] for l in open(f)]
c=collections.Counter(r['cls'] for r in R); n=len(R); print(n,'games')
for k,v in c.most_common(): 
    x=[r for r in R if r['cls']==k]; ph=collections.Counter('0-39' if r.get('ply',0)<40 else '40-79' if r['ply']<80 else '80+' for r in x if 'ply' in r)
    t=[r.get('tactic') for r in x if 'drop' in r and r['drop']>=.1]
    print(f'{k:15s} {v:3d} {v/n:.2f}  phase {dict(ph)}  mean drop {sum(r.get("drop",0) for r in x)/v:.2f}  tactic d<=2: {sum(z is not None and z<=2 for z in t)}, 3-4: {sum(z is not None and 3<=z<=4 for z in t)}, 5-10: {sum(z is not None and z>=5 for z in t)}, none: {sum(z is None for z in t)}')
if '-v' in sys.argv: pass
