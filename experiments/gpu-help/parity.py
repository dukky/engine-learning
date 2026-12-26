import sys; sys.argv=['net.py','B']
import re,json,subprocess,os
exec(open('net.py').read().split("D=load(sys.argv[1])")[0])
L=open('par.txt').read().splitlines(); T=[l for l in L if l[0]=='T']; Q=[l for l in L if l[0]=='Q']
open('parlab.txt','w').write(''.join(f'0|1|{q[2:]}\n' for q in Q)); f=[q.split('|')[1] for q in Q]
open('parf.txt','w').write('\n'.join(f)+'\n'); open('parp.txt','w').write(subprocess.run(['m/pol'],stdin=open('parf.txt'),capture_output=True,text=True).stdout)
src=open('net.py').read().split("D=load(sys.argv[1])")[0].replace("'fens.txt','pol.txt'","'parf.txt','parp.txt'").replace("'lab.txt'","'parlab.txt'"); exec(src)
D=load('B'); F=feats(D); m=[np.array([float(x) for x in l.split()][2:]) for l in open('model.txt')]
own=F['all the search has']@m[1]; al=F['all+net']@m[0]; t=np.array([[float(x) for x in l.split('|')[1:]] for l in T])
print(len(T),'largest difference own',abs(own-t[:,0]).max(),'net',abs(al-t[:,1]).max())
