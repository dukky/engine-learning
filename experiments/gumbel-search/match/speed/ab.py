# ab.py nodes rounds A B [C..]: all engines alive on one core, search by search in turn (order shuffled);
# fresh copies each round. Time ratio of sums per game pair; 95% interval by bootstrap over searches and rounds.
import sys,subprocess,re,os,shutil,random
nodes,rounds=int(sys.argv[1]),int(sys.argv[2]); bins=sys.argv[3:]
pre=os.environ.get("PRE","").split()
P=[]
for l in open(os.environ.get("POS","game.txt")):
    l=l.strip()
    if l and l[0]!="#": P.append(l)
class E:
    def __init__(s,b): s.p=subprocess.Popen(pre+[b],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True); s.go("uci\nisready","readyok")
    def go(s,x,end):
        s.p.stdin.write(x+"\n"); s.p.stdin.flush(); o=[]
        for l in s.p.stdout:
            o.append(l)
            if l.startswith(end): return o
        raise SystemExit("engine died")
R={b:[] for b in bins}; ok={b:True for b in bins}
for r in range(rounds):
    f={}
    for b in bins: f[b]="./tmp-%d-%s"%(os.getpid(),os.path.basename(b)); shutil.copy(b,f[b])
    e={b:E(f[b]) for b in random.sample(bins,len(bins))}
    for l in P:
        if l=="ucinewgame":
            for b in bins: e[b].go("ucinewgame\nisready","readyok")
            continue
        res={}
        for b in random.sample(bins,len(bins)):
            o="".join(x for x in e[b].go(l+"\ngo nodes %d"%nodes,"bestmove") if x.startswith(("info depth","bestmove")))
            u=re.search(r" time (\d+)",o); n=re.search(r" nodes (\d+)",o)
            res[b]=(int(u.group(1)) if u else 0,re.sub(r" (time|nps) \d+","",o),int(n.group(1)) if n else 0)
        for b in bins: ok[b]&=res[b][1]==res[bins[0]][1]
        if res[bins[0]][0]>=20:
            for b in bins: R[b].append(res[b][0])
    for b in bins: e[b].p.stdin.write("quit\n"); e[b].p.stdin.flush(); e[b].p.wait(); os.remove(f[b])
N=len(R[bins[0]]); idx=range(N)
def trimmed(q):
    q=sorted(q); k=len(q)//5; q=q[k:len(q)-k]; return sum(q)/len(q)
for b in bins:
    q=[x/y for x,y in zip(R[bins[0]],R[b])]
    bs=sorted(trimmed(random.choices(q,k=N)) for _ in range(1000))
    print("%-18s %7d ms  speed %.3f [%.3f, %.3f] %s"%(os.path.basename(b),sum(R[b])/rounds,trimmed(q),bs[25],bs[975],"same" if ok[b] else "DIFFERENT"),flush=True)
