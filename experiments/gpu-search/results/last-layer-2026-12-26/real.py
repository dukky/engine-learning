# What round 1 of the real tune says about the last layer, and about the offline prediction for it.
import sys,json,math,random
sys.path.insert(0,'rd/scripts'); import last_layer_tune as T
st=json.load(open('nb/real.json')); dirs=T.read_dirs('nb/dirs.txt',4); D=32
c,h=st['c'],st['h']; pairs=T.read_pairs(['nb/real0.log'],0,6000); s=T.slopes(pairs,[b for b,_ in dirs],st['seed'],'part'); sr=T.slopes(pairs,[b for b,_ in dirs],st['seed'],'result')
k=4*h*c*T.SCORE_PER_ELO; print('pairs',len(pairs),'c',c,'h',h)
Q=sum(a*a/v for a,v in s); print('sum z2 part %.1f result %.1f'%(Q,sum(a*a/v for a,v in sr)))
g=sum((a*a-v) for a,v in s)*h/k**2; sg=math.sqrt(sum(2*v*v for _,v in s))*h/k**2
print('gain available, unbiased: %.2f +- %.2f Elo'%(g,sg)); 
prec=[k*k/v for _,v in s]
r=random.Random(1)
def power(G,cut,n=20000,below=True):
    hit=0
    for _ in range(n):
        x=[r.gauss(0,1) for _ in range(D)]; f=math.sqrt(G/h/sum(a*a for a in x)) if G else 0
        q=sum((a*f*math.sqrt(p)+r.gauss(0,1))**2 for a,p in zip(x,prec)); hit+= q<=cut
    return hit/n
for G in (.25,.5,1,1.5,2,3): print('true gain %.2f: chance of a sum as low as this %.3f, of missing the mark of 40 %.3f'%(G,power(G,Q),power(G,40)))
# offline prediction: fitted step of the last layer (set A) on the tuned directions, by least squares of the eval change in the directions' own metric is not needed: compare moves by bias etc.
print('\nOffline wish for the tuned directions against the slopes found in games')
for target in (0,1):
    want={}
    for l in open('w2probe.out'):
        f=l.split()
        if f and f[0]=='WANT' and int(f[1])==target: want[(int(f[2]),int(f[3]))]=(float(f[4]),float(f[5]))
    x=[want[(b,j%4)][0] for j,(b,_) in enumerate(dirs)]; se=[want[(b,j%4)][1] for j,(b,_) in enumerate(dirs)]
    place=[a/k for a,v in s]; pse=[math.sqrt(v)/k for _,v in s]
    pred=h*sum(a*a-e*e for a,e in zip(x,se))
    # share f of the offline wish that games support: regression of places on wishes, by precision
    num=sum(p*a/q**2 for p,a,q in zip(place,x,pse)); den=sum(a*a/q**2 for a,q in zip(x,pse))
    print(['search score','game result'][target],'offline gain if taken at its word %.1f Elo; share supported by games %.3f +- %.3f'%(pred,num/den,1/math.sqrt(den)))
    print('  wishes:',' '.join('%.0f'%a for a in x)); print('  games :',' '.join('%.1f'%a for a in place)); print('  +-    :',' '.join('%.1f'%a for a in pse))
print('\nPower for the layers before: D directions, step so that a player loses about 15 Elo, mark at chance + 1 sd')
base_prec=[p/c**2 for p in prec]  # per squared step, 6000 pairs
for K in (4,8):
    D2=8*K; c2=math.sqrt(15/(h*D2)); cut=D2+math.sqrt(2*D2)
    pr=[base_prec[(j//K)*4]*c2*c2 for j in range(D2)]
    for G in (0,.25,.5,1,2):
        o=[]
        for games in (12000,24000,48000,96000):
            hit=0
            for _ in range(4000):
                x=[r.gauss(0,1) for _ in range(D2)]; f=math.sqrt(G/h/sum(a*a for a in x)) if G else 0
                hit+=sum((a*f*math.sqrt(p*games/12000)+r.gauss(0,1))**2 for a,p in zip(x,pr))>=cut
            o.append('%dk %.2f'%(games//1000,hit/4000))
        print(f'  D {D2} step {c2:.1f} true gain {G}:',', '.join(o))
v=[(float(l.split()[2])+float(l.split()[3]))/2 for l in open('nb/real0.log') if l.startswith('P ')]
m=sum(v)/len(v); sd=math.sqrt(sum((a-m)**2 for a in v)/len(v))
print('pair sd %.3f'%sd)
for G in (.5,1,2,3): 
    n=((1.96+.84)*sd/(G*T.SCORE_PER_ELO))**2; print(f'  a match that shows {G} Elo 80% of the time: {2*n:,.0f} games, {2*n/13100:.0f} h at 13,100 an hour')
