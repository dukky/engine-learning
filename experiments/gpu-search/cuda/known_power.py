# Known-answer test, planned on the model of spsasim.py: 15 constants, 6 start 2 c_end off and lose L Elo together, 9 start near their best
# (0.3 c_end off, random side). How much of L does a tune win back, and how often does the test pass (measured gain at least half of the
# measured loss, both matches with error se)?
import random,math
def tune(games,rate,K,seed,flight=5504,pairs=8):
    rnd=random.Random(seed); N=games//(2*pairs); late=flight//(2*pairs); A=.1*N
    v=[2.0]*6+[rnd.choice((-.3,.3)) for _ in range(9)]; P=15; q=[]; start=sum(k*x*x for k,x in zip(K,v))
    def apply(it):
        k,s,net=it; a=rate*.002*((A+N)/(A+k))**.602/(N/k)**.101
        for i in range(P): v[i]+=s[i]*a*net
    for k in range(1,N+1):
        c=(N/k)**.101; s=[rnd.choice((-1,1)) for _ in v]
        elo=-sum(K[i]*4*v[i]*s[i]*c for i in range(P)); g=2*pairs
        q.append((k,s,rnd.gauss(g*2*elo*.00144,.6*math.sqrt(g))))
        if len(q)>late: apply(q.pop(0))
    for it in q: apply(it)
    return start-sum(k*x*x for k,x in zip(K,v))
for L in (10,15):
    for games in (24000,48000):
        for rate in (1,2,3):
            K=[L/24]*6+[.3]*9; r=[tune(games,rate,K,s) for s in range(80)]; m=sum(r)/80; sd=(sum((x-m)**2 for x in r)/79)**.5
            rnd=random.Random(1); se=1.9; ok=sum(x+rnd.gauss(0,se)>=.5*(L+rnd.gauss(0,se)) for x in r for _ in range(50))/4000
            null=sum(rnd.gauss(0,math.hypot(se,2))>=.5*(L+rnd.gauss(0,se)) for _ in range(4000))/4000
            print(f'loss {L}, {games} games, rate {rate}: wins back {m:.1f} +- {sd:.1f}, passes {100*ok:.0f}%; a tuner that does nothing useful passes {100*null:.0f}%')
