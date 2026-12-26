import sys,json,math,random
sys.path.insert(0,'rd/scripts'); import last_layer_tune as T
S=T.SCORE_PER_ELO; dirs=T.read_dirs('nb/dirs.txt',4)
st=json.load(open('nb/real.json')); P=T.read_pairs(['nb/real0.log'],0,6000); c=st['c']
H={'own part':[.6,.6,.3,2.0,2.4,1.8,1.0,2.5],'own+above':[.9,1.1,.6,5.1,4.7,3.1,1.7,2.5],'whole result':[2.0,2.1,.6,5.7,6.4,1.7,1.2,3.8]}
true=29.1  # mean of the measured losses' centre values, 31.1 and what was won back 27.2
f={'own part':lambda sc,p,b:p[b],'own+above':lambda sc,p,b:p[b]+(p[b+1] if b<7 else 0),'whole result':lambda sc,p,b:sc}
r=random.Random(4)
def slopes(g):
    n=len(P); a=[0.0]*32; q=[0.0]*32
    for k,(sc,p) in P.items():
        s=T.signs(st['seed'],k,32)
        for j in range(32): y=g(sc,p,j//4); a[j]+=s[j]*y; q[j]+=y*y
    return [(x/n,(z/n-(x/n)**2)/n) for x,z in zip(a,q)]
def like(sl,Hb,G,tr): # G Elo spread as equal offsets
    t2=G/tr*100; L=0
    for j,(a,v) in enumerate(sl): w=v+(4*Hb[j//4]/400*c*S)**2*t2; L+=-0.5*(math.log(w)+a*a/w)
    return L
grid=[i*.1 for i in range(0,301)]
for n in f:
    sl=slopes(f[n]); Hb=H[n]; cap=sum(Hb)/true
    Ls=[like(sl,Hb,g,true) for g in grid]; m=max(Ls); up=max(g for g,l in zip(grid,Ls) if m-l<1.355)
    print('%-13s catches %.0f%% of the Elo; sum z2 %.1f; best guess of the gain in the last layer %.1f, 95%% upper bound %.1f'%(n,100*cap,sum(a*a/v for a,v in sl),grid[Ls.index(m)],up))
    # power of the old mark (40), and of a likelihood ratio at 16% false alarms
    for games in (12000,24000,48000):
        v=[x[1]*12000/games for x in sl]; o=[]
        def lr(z,g=3): return sum(-0.5*(math.log(1+(q:=(4*Hb[j//4]/400*c*S)**2*g/true*100/v[j]))-z[j]**2*q/(1+q)) for j in range(32))
        null=sorted(lr([r.gauss(0,1) for _ in range(32)]) for _ in range(4000)); cut=null[int(.84*4000)]
        for G in (1,2,3,5):
            hit=h40=0
            for _ in range(3000):
                z=[]
                for j in range(32): sd=4*Hb[j//4]/400*c*S*math.sqrt(G/true*100)/math.sqrt(v[j]); z.append(r.gauss(0,math.sqrt(1+sd*sd)))
                hit+=lr(z)>=cut; h40+=sum(x*x for x in z)>=40
            o.append('%d Elo: %.2f (old mark %.2f)'%(G,hit/3000,h40/3000))
        print('    %d games:'%games,', '.join(o))
