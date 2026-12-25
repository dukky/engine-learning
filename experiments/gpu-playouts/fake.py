import random,math
D='/private/tmp/claude-501/s/808620566713/scratchpad/playouts/fake/'
random.seed(1);p=open(D+'pos.txt','w');c=open(D+'c.txt','w');L=open(D+'long.txt','w');q=open(D+'q100.txt','w');v=open(D+'leaf2k.txt','w');o=open(D+'own10.txt','w');fx={k:open(D+k+'.txt','w') for k in('x1','x2','x4')}
s=lambda x:1/(1+math.exp(-x))
for i in range(300):
    p.write(f'{i} {random.choice([40,50])} e2e4\n');base=random.gauss(0,.6);t=[random.gauss(0,.12) for _ in range(random.choice([2,3,3]))]
    sc=sorted([(base+x+random.gauss(0,.12),j) for j,x in enumerate(t)],reverse=True);b=sc[0][0]
    for x,j in sc:
        m=f'm{j}';c.write(f'cand {i} {m} {int(x*200)} 20\n')
        for g in range(70):
            u=random.random();pr=s(base+t[j]);d=.6;r=2 if u<pr-d/2*4*pr*(1-pr) else 0 if u>pr+d/2*4*pr*(1-pr) else 1;L.write(f'g {i} {m} {g} {r} 80 1000 | 1 2\n')
        a=base+t[j]+random.gauss(0,.05);n=random.gauss(0,.1)
        for g in range(100):
            q.write(f'g {i} {m} {g} {2*(random.random()<s(a))} 30 1000 | {int(200*random.gauss(a,.3))} 0 0 0\n');v.write(f'g {i} {m} {g} -1 0 100 | {int(200*random.gauss(n,.3))}\n')
        o.write(f'best {i} {m} {int(200*(base+t[j]+random.gauss(0,.04)))} 25\n')
    for k,e in(('x1',.12),('x2',.08),('x4',.05)): fx[k].write(f"best {i} m{max(range(len(t)),key=lambda j:t[j]+random.gauss(0,e))} 0 20\n")
