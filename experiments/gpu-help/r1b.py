import subprocess,re,math
def stat(names):
    c=[0]*5
    for n in names:
        t=open(f'games/{n}/log').read(); p=re.findall(r'Ptnml\(0-2\): \[(.*?)\]',t)[-1]
        c=[a+int(b) for a,b in zip(c,p.split(','))]
    N=sum(c); s=[0,.25,.5,.75,1]; m=sum(a*b for a,b in zip(c,s))/N; sd=math.sqrt(sum(a*(b-m)**2 for a,b in zip(c,s))/N/N)
    e=lambda x:-400*math.log10(1/min(max(x,1e-6),1-1e-6)-1)
    return N,e(m),e(m-1.96*sd),e(m+1.96*sd),c
if __name__=='__main__':
    H="HelpMinDepth=6"
    A=[('both',"HelpEval=1 HelpMove=2"),('cut',"HelpCut=1"),('rest',"HelpMove=2 HelpRest=1024"),('move1',"HelpMove=1"),('far',"HelpFar=40"),('eval',"HelpEval=1"),('move2',"HelpMove=2"),
       ('evalR',"HelpEval=1 HelpRandom=1"),('move1R',"HelpMove=1 HelpRandom=1")]
    for n,o in A:
        subprocess.run(['./arm.sh',n+'_1','250','1','20000',f'{H} {o}']); r=stat([n+'_1'])
        if r[3]>=10:
            subprocess.run(['./arm.sh',n+'_2','250','251','20000',f'{H} {o}']); r=stat([n+'_1',n+'_2'])
        open('r1.txt','a').write('%s pairs %d Elo %.1f [%.1f, %.1f] %s\n'%(n,*r[:4],r[4]))
