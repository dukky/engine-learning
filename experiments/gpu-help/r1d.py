import subprocess,os,time,sys
from r1b import stat
def rows(): return open('r1.txt').read()
while 'rest pairs' not in rows(): time.sleep(5)
os.environ['BIN']='rdh3'
def arm(n,o,first=250,more=250,start=1):
    subprocess.run(['./arm.sh',n+'_1',str(first),str(start),'20000',f'HelpMinDepth=6 {o}']); r=stat([n+'_1'])
    if more and r[3]>=10:
        subprocess.run(['./arm.sh',n+'_2',str(more),str(start+first),'20000',f'HelpMinDepth=6 {o}']); r=stat([n+'_1',n+'_2'])
    open('r1.txt','a').write('%s pairs %d Elo %.1f [%.1f, %.1f] %s\n'%(n,*r[:4],r[4])); open('order.log','a').write(n+' '+time.strftime('%H:%M')+'\n')
arm('leaf','HelpLeaf=50')
arm('cut10k','HelpCut=1 HelpNodes=10000',150,0)
arm('both10k','HelpEval=1 HelpMove=2 HelpNodes=10000',150,0)
arm('leaf20','HelpLeaf=20')
arm('far','HelpFar=40')
arm('move1','HelpMove=1')
arm('eval','HelpEval=1')
arm('move2','HelpMove=2')
