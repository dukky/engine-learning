# interleaved timing with AVX-512 on or off. usage: ab.py ROUNDS WORK name=bin,net,off|on ...   first = baseline, copied as the duplicate control
import subprocess,sys,re,random,os,shutil,math,statistics as st
R=int(sys.argv[1]); W=sys.argv[2]; P=os.path.expanduser("~/agent-runs/speed/perf")
OFF={"MCTS_SIMD":"avx2","RUSTDUCK_NO_AVX512":"1","RUSTDUCK_NO_VNNI":"1","RUSTDUCK_NO_NNZ_COMPRESS":"1","GLIBC_TUNABLES":"glibc.cpu.hwcaps=-AVX512F,-AVX512VL,-AVX512BW,-AVX512DQ,-AVX512CD"}  # the last one: the C library's memcpy
arms=[a.split("=") for a in sys.argv[3:]]; arms=[(n,*v.split(",")) for n,v in arms]; arms.insert(1,("duplicate",*arms[0][1:]))
os.makedirs("ab",exist_ok=True); tag=os.getpid(); ENV=[]
for i,(n,b,net,x) in enumerate(arms):
    shutil.copy("bin/"+b,f"ab/{tag}-{i}")
    e={k:v for k,v in os.environ.items() if not k.startswith(("MCTS_","RUSTDUCK_"))}
    ENV.append({**e,"MCTS_XCLIP":"2","MCTS_QMODE":"1","MCTS_ROOTPUCT":"1","MCTS_NET":"nets/"+net+".mcn","MCTS_VNET":"nets/v1.mcn",**(OFF if x=="off" else {})})
def run(i,inp):
    r=subprocess.run([P,"stat","-x,","-e","cycles:u,instructions:u,task-clock:u,cpu/event=0x08,umask=0x20,name=u512/u",f"ab/{tag}-{i}"],stdin=open(inp),env=ENV[i],capture_output=True,text=True)
    v=[float(l.split(",")[0]) for l in r.stderr.splitlines() if re.match(r"^[\d.]+,",l)]
    if len(v)!=4: sys.exit("perf: "+r.stderr[-600:])
    return v,sum(int(x) for x in re.findall(r"nodes (\d+)",r.stdout)),re.sub(r"time \d+|nps \d+","",r.stdout)
N=range(len(arms)); start=[[min(x) for x in zip(*[run(i,"ready.txt")[0] for _ in range(3)])] for i in N]
D=[[] for _ in N]; O=[None]*len(arms); L=[0]*len(arms)
for r in range(R):
    o=list(N); random.shuffle(o)
    for i in o:
        v,n,h=run(i,W); D[i].append([(x-s)/n for x,s in zip(v,start[i])]); O[i]=h; L[i]=n
print(f"{R} rounds, {L[0]} leaves\n{'':12} cycles/leaf instr/leaf 512-bit uops/leaf  same output as the baseline")
for i in N:
    m=[st.median(x) for x in zip(*D[i])]; print(f"{arms[i][0]:12} {m[0]:10.0f} {m[1]:10.0f} {m[3]:12.2f}   {O[i]==O[0]}   {arms[i][1:]}")
for i in N[1:]:
    d=[math.log(x[0]/y[0]) for x,y in zip(D[i],D[0])]; m=st.mean(d); s=1.96*st.stdev(d)/math.sqrt(len(d))*1.1
    print(f"{arms[i][0]:12} {100*(math.exp(m)-1):+.1f}% [{100*(math.exp(m-s)-1):+.1f}, {100*(math.exp(m+s)-1):+.1f}] cycles")
for i in N: os.remove(f"ab/{tag}-{i}")
