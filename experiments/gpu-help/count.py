import subprocess,sys,collections,statistics as st
P=sys.argv[1]; N=int(sys.argv[2]); K=int(sys.argv[3])
fens=[l.strip() for l in open(P)][20:20+K]
fens=[f.replace(';',' moves ') for f in fens]
tot=collections.defaultdict(list)
for f in fens:
    r=subprocess.run(['./rdh'],input=f"setoption name Hash value 256\nsetoption name HelpMinDepth value 6\nsetoption name HelpLog value 2\nposition fen {f}\ngo nodes {N}\nquit\n",capture_output=True,text=True)
    V=[l.split() for l in r.stderr.splitlines() if l.startswith('V')]
    n=[int(l.split()[1]) for l in r.stderr.splitlines() if l.startswith('S')][-1]
    for D in (6,8,10,12,14):
        seen={};later=collections.defaultdict(list);v=0;nomove=0;gap=[];firstlow={}
        for _,k,d,m,fl in V:
            d=int(d);m=int(m);fl=int(fl)
            if k not in firstlow: firstlow[k]=m       # first met with depth>=6
            if d<D: continue
            v+=1; nomove+=not fl&1
            if k not in seen:
                seen[k]=m; gap.append((m-firstlow[k]))
        lead=[g for g in gap]
        tot[D].append((v,len(seen),nomove/max(v,1),sum(g>550 for g in gap)/max(1,len(gap)),sum(g>2750 for g in gap)/max(1,len(gap)),sum(g>27500 for g in gap)/max(1,len(gap)),sum(g>470000 for g in gap)/max(1,len(gap))))
print('depth visits unique share_without_table_move | share known (met at depth>=6) more than 550/2750/27500/470000 nodes before first visit at this depth')
for D,x in tot.items(): print(D,' '.join('%.3g'%st.mean(c) for c in zip(*x)), 'median unique',st.median(c[1] for c in x))
