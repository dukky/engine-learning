# game.py ENGINE HASH SIMS CREW: a recorded game, every move of ours searched with the tree kept: nodes left after each
import subprocess,sys,os,json,re
g=[g for g in json.load(open(os.environ["S"]+"/games100.json")) if len(g["moves"])>100][3]
p=subprocess.Popen([sys.argv[1]],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=dict(os.environ,MCTS_CREW=sys.argv[4]))
p.stdin.write(f"uci\nsetoption name Hash value {sys.argv[2]}\nisready\n"); out=[]
for k in range(10,10+2*int(sys.argv[5]),2):
    p.stdin.write(f"position {'fen '+g['fen'] if g['fen'] else 'startpos'} moves {' '.join(g['moves'][:k])}\ngo nodes {sys.argv[3]}\n"); p.stdin.flush()
    for l in p.stdout:
        if l.startswith("bestmove"): break
p.stdin.write("quit\n"); p.stdin.close()
import collections; L=p.stderr.read().splitlines(); print(collections.Counter(l for l in L if l.startswith('SWEEP')));
m=[list(map(int,re.findall(r"\d+",l)))[:6] for l in L if l.startswith("mem:")][1:]
print(sys.argv[1:], "nodes left (thousand)", [x[1]//1000 for x in m]); print("   places for nodes", m[-1][2]//128000, "blocks KB", [x[5]//1024 for x in m][::6], "boards/priors MB", m[-1][3]>>20, m[-1][4]>>20)
