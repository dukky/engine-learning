import json,glob,os,re,collections,statistics as st
D=os.environ["S"]+"/memout/"; G=collections.defaultdict(list)
for f in glob.glob(D+"out-*.jsonl"):
    e,t,tc,k=re.match(r"out-(\w+)-(\d+)-(\d+)-(\d+)",os.path.basename(f)).groups()
    for l in open(f): G[(e,int(t),int(tc))].append(json.loads(l))
q=lambda v,p:sorted(v)[min(len(v)-1,int(p*len(v)))]
for k in sorted(G):
    g=G[k]; mem=[m for x in g for m in x["mem"] if len(m)>10]
    print(k,"games",len(g),"left ms",[x["left"] for x in g],"turns",[x["turns"] for x in g],"peak MB",[x["peak"] for x in g])
    allm=[m for x in g for m in x["mem"]]
    if mem:
        M=lambda f:[f(m) for m in mem]
        use=M(lambda m:sum(m[5:9])/2**20); n=M(lambda m:m[4])
        last=[[m for m in x["mem"] if len(m)>10] for x in g]
        print("   nodes median/90/max M",[round(q(n,p)/1e6,2) for p in(.5,.9,1)],"held MB median/90/max",[round(q(use,p)) for p in(.5,.9,1)],"B/node",round(sum(use)*2**20/sum(n)),"kept share median",round(st.median(m[3]/max(1,p[4]) for L in last for p,m in zip(L,L[1:])),3),"new sims median/max M",round(st.median(M(lambda m:(m[4]-m[3])/1e6)),2),round(max(M(lambda m:(m[4]-m[3])/1e6)),2))
        print("   by game: max held",[round(max(sum(m[5:9]) for m in L)/2**20) for L in last],"rss at first think",[L[0][-2] for L in last])
