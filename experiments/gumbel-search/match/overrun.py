# overrun.py BIN NETS_DIR GAMES_GLOB LABEL=ENV,ENV ...: time per move against a constant 490 ms target, by move number after a new game
import glob,json,os,random,statistics as st,subprocess,sys,time
N=sys.argv[2].rstrip("/")+"/"
G=[json.loads(l) for f in sorted(glob.glob(sys.argv[3]))[:6] for l in open(f)]
G=random.Random(3).sample([g for g in G if g["plies"]>70],6)
def close(p):
    # orderly end: quit, wait, and only then let the pipes go
    try:
        p.stdin.write("quit\n"); p.stdin.flush(); p.stdin.close(); p.wait(timeout=5)
    except Exception:
        p.kill(); p.wait()
    p.stdout.close()
def run(env):
    e={**os.environ,"MCTS_NET":N+"p1b.mcn","MCTS_VNET":N+"v1.mcn","MCTS_QMODE":"1","MCTS_ROOTPUCT":"1","MCTS_NRESOLVE":"1","MCTS_CONVERT":"0","MCTS_EARLYSTOP":"0",**env}
    p=subprocess.Popen([sys.argv[1]],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1,env=e)
    say=lambda s:p.stdin.write(s+"\n")
    def until(w):
        while not p.stdout.readline().startswith(w): pass
    say("isready"); until("readyok"); out=[]
    for g in G:
        say("ucinewgame"); say("isready"); until("readyok"); row=[]
        for k in range(12):
            say("position "+g["start"]+" moves "+" ".join(g["moves"][:10+2*k])); t=time.perf_counter()
            say("go wtime 4000 btime 4000 winc 0 binc 0"); until("bestmove"); row.append((time.perf_counter()-t)*1e3)
        out.append(row)
    close(p); return out
arms=[(a.split("=",1)[0],dict(x.split(":") for x in a.split("=",1)[1].split(",") if x)) for a in sys.argv[4:]]
R={n:[] for n,_ in arms}
for rep in range(2):
    for n,e in arms: R[n]+=run(e)
for n,_ in arms:
    c=lambda a,b:[r[k] for r in R[n] for k in range(a,b)]
    print(f"{n:22s} target 490 | move 1 {st.median(c(0,1)):.0f}  2-3 {st.median(c(1,3)):.0f}  4-6 {st.median(c(3,6)):.0f}  7-12 {st.median(c(6,12)):.0f} | all: median {st.median(c(0,12)):.0f} mean {st.mean(c(0,12)):.0f} worst {max(c(0,12)):.0f}")
