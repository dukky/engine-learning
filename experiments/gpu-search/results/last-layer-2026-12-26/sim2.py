# The script's own estimator on made-up games: h of each bucket differs from the assumed one by up to a factor `mis` either way.
import sys,math,random
sys.path.insert(0,'/private/tmp/claude-501/s/808620566713/scratchpad/nettune/rd/scripts'); import last_layer_tune as T
share=[.03,.063,.092,.129,.171,.181,.150,.076]
def one(K,c,h,prior,rounds,pairs,G,mis,seed,sd=.24,parts=True,damage=None):
    r=random.Random(seed); D=8*K; hb=[h*mis**r.uniform(-1,1) for _ in range(8)]
    x=[r.gauss(0,1) for _ in range(D)] if damage is None else [damage*r.choice((-1,1)) for _ in range(D)]
    if damage is None:
        L=sum(hb[j//K]*v*v for j,v in enumerate(x)); x=[v*math.sqrt(G/L) for v in x]
    loss=lambda t: sum(hb[j//K]*(t[j]-x[j])**2 for j in range(D))
    t=[0.0]*D; R=[]
    for q in range(rounds):
        s=[]
        for j in range(D):
            var=sd*sd*(share[j//K] if parts else 1)/pairs
            s.append((r.gauss(4*hb[j//K]*(x[j]-t[j])*c*T.SCORE_PER_ELO,math.sqrt(var)),var))
        R.append((t,s)); t,z=T.estimate(R,c,h,prior)
    return loss([0]*D),loss(t),sum(v*v for v in z)
def m(n=300,**a):
    v=[one(seed=s,**a) for s in range(n)]; g=[a-b for a,b,_ in v]; mu=sum(g)/n
    return sum(a for a,_,_ in v)/n,mu,math.sqrt(sum((x-mu)**2 for x in g)/n),sum(z for _,_,z in v)/n
if __name__=="__main__":
    h=float(sys.argv[1])
    for G in (0.001,2,5):
      for K in (2,4,8):
        for P in (8,16):
          c=math.sqrt(P/(h*8*K))
          for tot in (12000,24000,48000):
            print(f"G {G:5} K {K} cost {P} step {c:.1f} pairs {tot}:",' '.join(f"mis{mis}: gain {a[1]:+.2f}+-{a[2]:.2f} zz {a[3]:.0f}" for mis in (1,3) for a in [m(K=K,c=c,h=h,prior=math.sqrt(2/(h*8*K)),rounds=4,pairs=tot//4,G=G,mis=mis)]),flush=True)
