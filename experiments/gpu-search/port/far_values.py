import subprocess,os
S=os.environ.get('SCRATCH', '.')  # with brT/bin/ (the engine library, tune feature)
names="AspirationWindow LmrCutNode1024 LmrPriority1024 NmpBase1024 ReverseFutilityMarginD2 ReverseFutilityMarginD3 FutilityMarginD1 SeeQuietMargin SeMarginPerDepth16 TtPvLmr1024 LmrFull1024 MarginFullPct LmrChildEval1024 LmrExtra1024 LmrTableDiv LmrTableBase".split()
d=[21,2240,1040,4608,90,249,75,17,28,1024,0,0,1056,1143,1940,-260]
for n,v in [('FutilityMarginD1',20),('ReverseFutilityMarginD2',20),('ReverseFutilityMarginD3',100),('NmpBase1024',2048),('LmrTableBase',-900),('SeeQuietMargin',6),('FutilityMarginD1',160),('LmrCutNode1024',4096)]:
    x=list(d);x[names.index(n)]=v
    p=f'{S}/far.sets';open(p,'w').write(' '.join(map(str,d))+'\n'+' '.join(map(str,x))+'\n')
    o=subprocess.run(['nice','./bin/setsmatch','bin/desk/starts40k.bin','32000','300','2000',p],capture_output=True,text=True,env=dict(os.environ,RD_BRIDGE=S+'/brT/bin/librustduck_bridge.dylib')).stdout.splitlines()[-1]
    print(n,v,'| default wins by',o,flush=True)
print('FARDONE',flush=True)
