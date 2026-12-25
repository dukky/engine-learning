# How much do late steps cost a tune? 16 constants, each starting 2 c_end from its best value; being off by x c_end costs K x^2 Elo.
import random,math,sys
def tune(games,pairs,flight,K,rate,seed,start=2.0,P=16):
    rnd=random.Random(seed); N=games//(2*pairs); late=flight//(2*pairs); A=.1*N
    v=[start]*P; q=[]
    def apply(it):
        k,s,net=it
        a=rate*.002*((A+N)/(A+k))**.602/(N/k)**.101
        for i in range(P): v[i]+=s[i]*a*net
    for k in range(1,N+1):
        c=(N/k)**.101; s=[rnd.choice((-1,1)) for _ in v]
        elo=sum(-K*((v[i]+s[i]*c)**2-(v[i]-s[i]*c)**2) for i in range(P))
        g=2*pairs; net=rnd.gauss(g*2*elo*.00144,.6*math.sqrt(g))
        q.append((k,s,net))
        if len(q)>late: apply(q.pop(0))
    for it in q: apply(it)
    return sum(K*x*x for x in v)
def mean(**a): 
    r=[tune(seed=s,**a) for s in range(60)]; return sum(r)/len(r)
print('start only 0.5 c_end away, 6,016 games late, 8 pairs')
for K in (.25,1):
    for games in (24000,48000):
        print(' K',K,'lost at the start',16*K*.25,'games',games,' '.join(f'rate {r}: {mean(games=games,pairs=8,flight=6016,K=K,rate=r,start=.5):.1f};' for r in (1,2,4)))
