# In the known-answer logs the damage is known: where in the game does a direction's effect show? Elo of the whole 32 x 10^2 damage seen through each part.
import sys,json,math,random
sys.path.insert(0,'rd/scripts'); import last_layer_tune as T
S=T.SCORE_PER_ELO; dirs=T.read_dirs('nb/dirs.txt',4)
logs=[]
for f in ('nb','known'):
    st=json.load(open(f+'/tune.json')); truth=[-float(x) for x in open(f+'/truth.txt').read().split()[2:]]
    for r,(centre,_) in enumerate(st['rounds']):
        p=T.read_pairs([f'{f}/round{r}.log'],r*st['pairs'],(r+1)*st['pairs']); logs.append((st,[t-c for t,c in zip(truth,centre)],p))
def h_of(pick,bs):   # least squares: y ~ sum_j 4 h c S d_j s_j, one h for the buckets bs
    num=den=res=0
    for st,d,p in logs:
        K=4*st['c']*S
        for k,(score,part) in p.items():
            s=T.signs(st['seed'],k,32)
            for b in bs:
                x=K*sum(d[j]*s[j] for j in range(4*b,4*b+4)); y=pick(score,part,b); num+=x*y; den+=x*x; res+=x*x*y*y
    return num/den, math.sqrt(res)/den
def lag(L): return lambda sc,p,b: sum(p[b+l] for l in L if 0<=b+l<8)
rows=[('part 2 above',lag([2])),('part above',lag([1])),('own part',lag([0])),('part below',lag([-1])),('2 below',lag([-2])),('3 to 7 below',lag([-3,-4,-5,-6,-7])),('own+above',lag([0,1])),('own+above+below',lag([-1,0,1])),('own and all below',lag(range(-7,1))),('from above to the end',lag(range(-7,2))),('whole result',lambda sc,p,b:sc)]
for n,f in rows:
    o=[h_of(f,[b]) for b in range(8)]; a=sum(400*h for h,_ in o); e=math.sqrt(sum((400*x)**2 for _,x in o))
    print('%-22s Elo %5.1f +- %.1f | by bucket'%(n,a,e),' '.join('%5.1f+-%.1f'%(400*h,400*x) for h,x in o))
print('own+above, each check alone (Elo of 32 x 10^2; true losses: nuremberg 31.1, won back 27.2; laptop 33.6, 20.7)')
keep=logs
for name,sel in (('nuremberg',logs[:4]),('laptop',logs[4:])):
    logs=sel
    for n,f in (('own part',lag([0])),('own+above',lag([0,1])),('whole result',lambda sc,p,b:sc)):
        o=[h_of(f,[b]) for b in range(8)]; print('  %-10s %-13s %5.1f +- %.1f'%(name,n,sum(400*h for h,_ in o),math.sqrt(sum((400*x)**2 for _,x in o))),' '.join('%5.1f'%(400*h) for h,_ in o))
