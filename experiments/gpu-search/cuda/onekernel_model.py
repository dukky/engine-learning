#!/usr/bin/env python3
"""Forecast (use `measured`; the others came before the timings of 25 December and are too high) of the card's time a round: today's two kernels in turn against other arrangements.
Model of one processor (28 on a GTX 1080 Ti): m busy warps each run at 1/(1+b(m-1)) of their speed alone.
  step warp alone: S cycles x a lognormal factor of mean 1 and spread s; net warp alone: L cycles.
  A cap on evaluations a processor (far memory, power): 10.9 M/s for the card, measured (nettest.txt).
Inputs measured before: 228,000 cycles a step warp with 8 resident (budget 1, whole games); 375 against 610 thousand
cycles with 1 and 7 resident (an older build), so b = 0.104; requests a lane and round (fill) and evaluations a node."""
import random, math, heapq, sys
SM, CAP = 28, 10.9e6
class P: b=0.104; S=228e3/(1+0.104*7); L=26e3; s=0.45; gap=5e-6; mhz=1.9e9; cap_step=8; cap_net=12
def work(p, rng, mean): return mean*math.exp(rng.gauss(0,p.s)-p.s*p.s/2)
def drain(p, jobs, slots, rng, cap_evals=False, group=1):
    """time to run a list of jobs (cycles alone) through `slots` places of one processor, blocks of `group` warps"""
    blocks=[jobs[i:i+group] for i in range(0,len(jobs),group)]; blocks.reverse()
    run=[]; t=0.0  # run: lists of remaining work a block
    while blocks or run:
        while blocks and sum(max(len(r),group) for r in run)+group<=slots: run.append(list(blocks.pop()))
        m=sum(1 for r in run for x in r if x>0)
        rate=1/(1+p.b*(m-1))
        if cap_evals: rate=min(rate, CAP/SM/p.mhz*p.L/m)
        d=min(x for r in run for x in r if x>0)
        t+=d/rate
        for r in run:
            for i in range(len(r)): r[i]=max(0,r[i]-d) if r[i]>d*1.0000001 else 0
        run=[r for r in run if any(r)]
    return t
def sync(p, lanes, fill, rounds=60, seed=1, parts=1):
    rng=random.Random(seed); W=math.ceil(lanes/32); step=net=0
    for _ in range(rounds):
        # warps handed out in blocks of 2 to processors as they get free: list scheduling approximated by an even split of a shuffled list
        jobs=[work(p,rng,p.S) for _ in range(W)]
        per=[[] for _ in range(SM)]
        for i in range(0,W,2): per[(i//2)%SM]+=jobs[i:i+2]
        ts=sorted(drain(p,j,p.cap_step,rng,group=2) for j in per if j)
        # late blocks go to processors that are free first: between even and perfect sharing
        mean=sum(ts)/len(ts); step+= max(max(jobs)*1.0, (ts[-1]+mean)/2 if W/SM>p.cap_step else ts[-1])
        R=int(lanes*fill); q=[p.L]*max(1,round(R/SM)); net+=drain(p,q,p.cap_net,rng,True,4)
    return step/rounds/p.mhz, net/rounds/p.mhz, 3*p.gap
def asyn(p, lanes, fill, slots=8, ms=0.03, seed=1, sms=6, extra=0.0, spin=0.0, netL=1.0):
    """one block a processor; a warp steps a group whose evaluations are all there, else evaluates one request, else waits.
    returns rounds a group and second"""
    rng=random.Random(seed); total=0; T=ms*p.mhz
    for k in range(sms):
        n=lanes/32/SM; g=int(n)+(rng.random()<n-int(n)) if n<40 else int(n)
        if g==0: continue
        ready=list(range(g)); queue=[]; left=[0]*g; run=[]; t=0; done=0
        while t<T:
            while len(run)<slots and (ready or queue):
                if ready: x=ready.pop(0); run.append([work(p,rng,p.S*(1+extra)),'s',x])
                else: x=queue.pop(0); run.append([p.L*netL,'n',x])
            m=len(run)+spin*(slots-len(run)); nn=sum(r[1]=='n' for r in run)
            rs=1/(1+p.b*(m-1)); rn=min(rs, CAP/SM/p.mhz*p.L/nn) if nn else rs
            d=min(r[0]/(rn if r[1]=='n' else rs) for r in run); t+=d
            for r in run: r[0]-=d*(rn if r[1]=='n' else rs)
            for r in [r for r in run if r[0]<=1e-6]:
                run.remove(r); x=r[2]
                if r[1]=='s':
                    done+=1; e=sum(rng.random()<fill for _ in range(32)); left[x]=e
                    if e: queue+= [x]*e
                    else: ready.append(x)
                else:
                    left[x]-=1
                    if not left[x]: ready.append(x)
        total+=done/t
    return total/sms*SM*p.mhz  # group rounds a second on the card
def streams(p,lanes,fill,K,launch=8e-6,ms=0.02,seed=1):
    """K groups of games with a stream each, kernels of all groups on the card together; each keeps its own barrier.
    Whole-card model with an even spread of blocks: registers 2048 a thread place, step 255, net 163."""
    rng=random.Random(seed); T=ms; W=max(1,round(lanes/32/K)); t=0.0; done=0
    # state a group: phase, list of jobs waiting, running count
    free=[2048]*SM; run=[[] for _ in range(SM)]  # entries [left, kind, group]
    pend=[]; out=[0]*K; at=[(0.0,k,'s') for k in range(K)]; heapq.heapify(at); phase=['']*K; h=launch
    def fill_sm():
        i=0
        while i<len(pend):
            kind,k,js=pend[i]; need=len(js)*(255 if kind=='s' else 163)
            q=max(range(SM),key=lambda x:free[x])
            if free[q]<need: 
                i+=1
                if i>=3*K: break
                continue
            free[q]-=need; pend.pop(i)
            b=[need,len(js)]
            for j in js: run[q].append([j,kind,k,b])
    while t<T:
        while at and at[0][0]<=t:
            _,k,kind=heapq.heappop(at)
            if kind=='s':
                j=[work(p,rng,p.S) for _ in range(W)]; bl=[j[i:i+2] for i in range(0,W,2)]
            else:
                R=max(1,sum(rng.random()<fill for _ in range(W*32))); j=[p.L]*R; bl=[j[i:i+4] for i in range(0,R,4)]
            phase[k]=kind; out[k]=len(j); pend.extend((kind,k,b) for b in bl)
        fill_sm()
        d=(at[0][0]-t) if at else 1e9
        rates=[]
        for q in range(SM):
            m=len(run[q]); nn=sum(r[1]=='n' for r in run[q])
            rs=p.mhz/(1+p.b*(m-1)) if m else 0; rn=min(rs,CAP/SM*p.L/nn) if nn else 0
            rates.append((rs,rn))
            for r in run[q]: d=min(d,r[0]/(rn if r[1]=='n' else rs))
        d=max(d,1e-9); t+=d
        for q in range(SM):
            rs,rn=rates[q]; keep=[]
            for r in run[q]:
                r[0]-=d*(rn if r[1]=='n' else rs)
                if r[0]>1e-3: keep.append(r); continue
                r[3][1]-=1
                if not r[3][1]: free[q]+=r[3][0]
                k=r[2]; out[k]-=1
                if not out[k]:
                    if r[1]=='s': heapq.heappush(at,(t+2*p.gap,k,'n'))
                    else: done+=1; heapq.heappush(at,(t+p.gap,k,'s'))
            run[q]=keep
    return done*W/t
cases=[("2112 b2",2112,.49,.505,1.93e9,1.7),("2112 b1",2112,.292,.512,1.93e9,1.0),("5600 b2",5600,.49,.505,1.85e9,1.7),("4096 1k",4096,.25,.36,1.935e9,1),("16384 1k",16384,.262,.37,1.80e9,1),("30000 1k",30000,.27,.38,1.75e9,1),("30000 5k",30000,.32,.51,1.70e9,1)]
def barrier(p,lanes,fill,slots=8,rounds=80,netL=1.25,extra=.1):
    """several rounds in one launch, all warps of a processor's block meet after the steps and after the evaluations"""
    rng=random.Random(1); r=0; n=6
    for q in range(n):
        g=lanes/32/SM; k=max(1,int(g)+(rng.random()<g-int(g))) ; t=0
        for _ in range(rounds):
            t+=drain(p,[work(p,rng,p.S*(1+extra)) for _ in range(k)],slots,rng)
            e=sum(rng.random()<fill for _ in range(32*k))
            if e: t+=drain(p,[p.L*netL]*e,slots,rng,True)
        r+=k*rounds/t
    return r/n*SM*p.mhz
def calibrate():
    base=[(4096,.25,.36,9.02,1.935e9),(16384,.262,.37,13.22,1.80e9),(30000,.27,.38,14.03,1.75e9),(30000,.32,.51,12.27,1.70e9)]
    best=None
    for s in (.2,.3,.4,.5,.6,.7):
        for L in (20e3,26e3,32e3):
            p=P(); p.s=s; p.L=L; row=[]
            for lanes,fill,ev,mnps,mhz in base:
                p.mhz=mhz; a=sync(p,lanes,fill,30); row.append(lanes*fill/ev/sum(a)/1e6/mnps)
            print(f"s={s} L={L:.0f} forecast/measured:"," ".join(f"{x:.2f}" for x in row))
def forecast():
    for s in (.3,.4,.5):
        for name,lanes,fill,ev,mhz,sc in cases:
            p=P(); p.s=s; p.S*=sc; p.mhz=mhz
            m=lambda gr: gr*32*fill/ev/1e6
            a=sync(p,lanes,fill,40); now=m(lanes/32/sum(a))
            o=[f"now {now:5.2f} (step {a[0]*1e6:.0f} net {a[1]*1e6:.0f} gaps {a[2]*1e6:.0f} us)"]
            for lab,kw in (("own block",{}),("+10% step",dict(extra=.1)),("+10% step, net x1.25",dict(extra=.1,netL=1.25)),("+20%, x1.25, spin .5",dict(extra=.2,netL=1.25,spin=.5))):
                o.append(f"{lab} {m(asyn(p,lanes,fill,**kw))/now:.2f}x")
            if lanes<=5600:
                for K in (2,4,8): o.append(f"{K} streams {m(streams(p,lanes,fill,K))/now:.2f}x")
            else: o.append(f"2 streams {m(streams(p,lanes,fill,2,ms=.008))/now:.2f}x")
            print(f"s={s} {name}: "+"; ".join(o),flush=True)
def blocks():
    for name,lanes,fill,ev,mhz,sc in cases:
        p=P(); p.s=.4; p.S*=sc; p.mhz=mhz
        now=lanes/32/sum(sync(p,lanes,fill,40))
        print(name, f"barrier a block {barrier(p,lanes,fill)/now:.2f}x  role switching {asyn(p,lanes,fill,extra=.1,netL=1.25,ms=.06,sms=12)/now:.2f}x")
# With the slowest step, requests and speeds measured on 25 December (results/card-2026-12-25/few-games.txt); the columns: steps and evaluations as
# dear as today, 5% dearer, 10% dearer. L: cycles of an evaluation alone; the right one makes the model round equal the measured.
def go(name,warps,A,mean,slow,req,mnps,nodes,mhz):
    games=warps*A; fill=req/games
    res=min(8,warps/SM); 
    for L in (28e3,32e3,36e3):
        p=P(); p.mhz=mhz; p.L=L
        # spread from slowest/mean, by search
        best=None
        for s in [x/100 for x in range(5,60,3)]:
            rng=random.Random(1); r=sum(max(math.exp(rng.gauss(0,s)-s*s/2) for _ in range(warps)) for _ in range(300))/300
            if best is None or abs(r-slow/mean)<best[0]: best=(abs(r-slow/mean),s)
        p.s=best[1]; p.S=mean/(1+p.b*(res-1))
        q=[p.L]*round(req/SM); net=drain(p,q,12,random.Random(1),True,4)/mhz
        now=nodes/mnps/1e6   # measured time a round
        model=slow/mhz+net+3*p.gap
        out=[]
        for extra,nl in ((0,1),(.05,1.05),(.1,1.1)):
            # asyn draws 32 a group; use fill*A/32
            r=asyn(p,warps*32,fill*A/32,extra=extra,netL=nl,ms=.06,sms=10)
            out.append(r/warps*now)
        print(f"{name} L={L:.0f} s={p.s}: round measured {now*1e6:.0f} us = slowest step {slow/mhz*1e6:.0f} (mean {mean/mhz*1e6:.0f}) + net model {net*1e6:.0f} + gaps; model {model*1e6:.0f}; one kernel "+" / ".join(f"{x:.2f}x" for x in out))
def measured():
    go("full, 2 passes",132,16,254750,347067,1271,5.55,1940,1.93e9)
    go("full, 1 pass",132,16,145148,209472,785,5.25,785/.655,1.93e9)
    go("mid, 2 passes",175,32,390559,528195,3395,7.9,5200,1.85e9)
if __name__=="__main__": {"calibrate":calibrate,"forecast":forecast,"blocks":blocks,"measured":measured}[sys.argv[1]]()
