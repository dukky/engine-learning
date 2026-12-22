import re,sys,statistics as st
rows=[]
for l in open(sys.argv[1]):
    ms=re.findall(r'nodes (\d+) distinct (\d+) visits-on-copies ([\d.]+)',l)
    c=re.search(r'^(\d+) clk (\S+) t (\d+)',l)
    if ms: n,d,v=ms[-1]; rows.append((int(c[1]),float(c[3]),int(n),1-int(d)/int(n),float(v)))
for lo,hi in ((0,40),(40,80),(80,999)):
    r=[x for x in rows if lo<=x[0]<hi and x[2]>5000]
    if r: print(f'plies {lo}-{hi}: {len(r)} searches, ms median {st.median(x[1] for x in r):.0f}, nodes median {st.median(x[2] for x in r):.0f}, repeated nodes mean {st.mean(x[3] for x in r):.3f} (min {min(x[3] for x in r):.3f}), visits on copies mean {st.mean(x[4] for x in r):.3f}')
