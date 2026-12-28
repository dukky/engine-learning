"""stepcount.py X.lines PROF gen|hand SRC : static warp instructions of each step times how often it runs"""
import re,sys,collections
lines,prof,kind,src=sys.argv[1:5]
S=open(src).read().split('\n'); step={}
if kind=='gen':
    cur='-'; tag='rules_staged.h'
    for i,l in enumerate(S,1):
        m=re.search(r'if \(W_AT\(S_(\w+)\)\)',l)
        if 'GEN_GROUP' in l: cur='(groups)'
        if m: cur=m[1]
        elif l.startswith('GEN_MEET'): cur='(meet)'
        step[i]=cur
else:
    tag='rd_warp.h'; cur='-'; on=False
    for i,l in enumerate(S,1):
        if 'inline void warp_play(' in l: on=True; cur='(loop)'
        if on and l.startswith('}'): on=False; cur='-'
        m=re.search(r'if \(.*W_ON\(PH_(\w+)\)',l)
        if m and on: cur=m[1].lower()
        if on: step[i]=cur
V={}
for l in open(prof):
    m=re.match(r'\s+(\w+)\s+[\d.]+%\s+(\d+) cycles each, ([\d.]+) a node',l)
    if m: V[m[1]]=float(m[3])
chain=[]; n=collections.Counter(); mem=collections.defaultdict(collections.Counter); fn=''; pend=[]; fresh=True
for l in open(lines):
    if l.startswith('.text.') or '.section' in l and '.text' in l: fn=l
    if '//## File' in l:
        if not fresh: pend=[]; fresh=True
        pend.append(re.findall(r'File "([^"]*)", line (\d+)',l)); continue
    m=re.match(r'\s+/\*[0-9a-f]+\*/\s+(?:\{\s*)?(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)([.\w]*)',l)
    if not m: continue
    fresh=False
    if 'warp_k' not in fn: continue
    who='(other)'
    fs=[x for c in pend for x in c]
    for f,k in fs:
        if f.endswith(tag) and int(k) in step: who=step[int(k)]
    n[who]+=1; o=m[1]
    if o in('LDS','STS','LDG','STG','LDL','STL','LDC','SHFL','VOTE','ATOM','DEPBAR','SYNC','BRK','SSY','PBK','BRA'): mem[who][o]+=1
tot=collections.Counter(); T=0
print(f"{'step':16}{'instr':>7}{'a node':>8}{'per node':>9}  LDS  STS  LDG  STG  LDL  STL")
rows=[]
for k in n:
    v=V.get(k,0); rows.append((n[k]*v,k,v))
    for o in mem[k]: tot[o]+=mem[k][o]*v
    T+=n[k]*v
for x,k,v in sorted(rows,key=lambda r:(-r[0],-n[r[1]])):
    if x>3 or v==0 and n[k]>100: print(f"{k:16}{n[k]:7}{v:8.3f}{x:9.0f}  "+' '.join(f"{mem[k][o]:4}" for o in('LDS','STS','LDG','STG','LDL','STL')))
print('total a node',round(T),{o:round(x,1) for o,x in tot.items()})
