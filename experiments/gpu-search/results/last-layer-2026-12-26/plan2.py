# What 24,000 more games could bring: true offsets drawn at random for a gain G still to be had; 36,000 games in all at the starting centre; then a match of 40,000 games.
import math,random
exec(open('fix.py').read().split("for n in f:")[0])
Hb=H['own+above']; sl=slopes(f['own+above']); r=random.Random(9)
for prior2 in (4,8.6,20):
  for G in (0,1,2,3,5,8):
    got=[];go=0;conf=0;N=4000;gg=0
    for _ in range(N):
        t=[r.gauss(0,1)*math.sqrt(G/true*100) for _ in range(32)]; q=0; gain=0
        for j in range(32):
            k=4*Hb[j//4]/400*c*S; h=Hb[j//4]/.68/400; v=sl[j][1]
            new=k*t[j]+r.gauss(0,math.sqrt(v/2)); old=k*t[j]+r.gauss(0,math.sqrt(v)); q+=new*new/(v/2)
            m=(new*2+old)/3; w=k*k/(v/3); est=(m/k)*w/(w+1/prior2); gain+=h*(t[j]**2-(t[j]-est)**2)
        got.append(gain)
        if q>=40: go+=1; gg+=gain; conf+= gain+r.gauss(0,1.02)>1.96*1.02
    print('prior %.1f units, to be had %d Elo: tuned gain %.2f; new games pass the mark %.2f; and the match is clearly above 0 %.2f'%(math.sqrt(prior2),G,sum(got)/N,go/N,conf/N))
