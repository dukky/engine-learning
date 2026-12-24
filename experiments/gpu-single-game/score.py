# Simulated card against one CPU thread: score.py REFS... -- RUN...   (REFS: baseline curves and deep references)
# For each run: the speed-up in time to depth (the last depth finished, CPU at NPS nodes/s), and how often the move chosen
# at the end equals the deep reference's, beside the CPU's own at the same time.
import json,math,sys,random
import os
NPS=float(os.environ.get("NPS","2.75e6"))
a=sys.argv[1:]; k=a.index('--')
ref={}
for f in a[:k]:
    for l in open(f): r=json.loads(l); ref[r['i']]=r
def cpu_time(r,d):
    for x in r['base']:
        if x[0]==d: return x[3]/NPS
def cpu_at(r,t):
    b=r['base'][0]
    for x in r['base']:
        if x[3]<=t*NPS: b=x
    return b
for f in a[k+1:]:
    logs=[];ok=cok=n=0;dg=dc=0;nodes=busy=0;s=0
    for l in open(f):
        try: q=json.loads(l)
        except Exception: continue
        r=ref.get(q['i'])
        if not r or not q['it']: continue
        n+=1; nodes+=q['nodes']/q['s']; busy+=q['busy']; s+=q['s']
        last=q['it'][-1]; dg+=last[0]
        t=cpu_time(r,last[0])
        if t: logs.append(math.log(t/last[5]))
        c=cpu_at(r,q['s']); dc+=c[0]
        ok+=q['bm']==r['rm']; cok+=c[4]==r['rm']
    if not n: continue
    m=sum(logs)/len(logs); sd=(sum((x-m)**2 for x in logs)/max(len(logs)-1,1)/len(logs))**.5
    print(f"{f.split('/')[-1]:34s} n={n:3d} t={s/n:5.2f}s depth {dg/n:5.1f} (CPU {dc/n:5.1f}) speed-up {math.exp(m):7.4f} [{math.exp(m-2*sd):.4f}, {math.exp(m+2*sd):.4f}]  move=ref {ok}/{n} (CPU {cok}/{n})  {nodes/n/1e6:6.2f} M nodes/s, {busy/n:7.1f} at work")
