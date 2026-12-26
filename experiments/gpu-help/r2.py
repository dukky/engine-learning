import subprocess,os
from r1b import stat
D=os.getcwd(); os.environ.update(BIN='rdnet',CONC='4',MCTS_NET=D+'/m/p.mcn',HELP_MODEL=D+'/model.txt')
for n,o in [('net1','HelpNet=1 HelpNetLine=1'),('own1','HelpNet=2 HelpNetLine=1'),('net03','HelpNet=1 HelpNetLine=0')]:
    subprocess.run(['./arm.sh',n,'500','2001','50000','HelpMinDepth=64 '+o]); r=stat([n])
    open('r2.txt','a').write('%s pairs %d Elo %.1f [%.1f, %.1f] %s\n'%(n,*r[:4],r[4]))
