import json,random,math,sys
R=[json.loads(l) for l in open('second.jsonl')]; random.seed(1)
p=lambda c:1/(1+10**(-max(-1500,min(1500,c))/300))    # points from the judge's score, only to tame big scores
def boot(f,n=4000):
    x=[f(r) for r in R]; b=sorted(sum(random.choice(x) for _ in x)/len(x) for _ in range(n)); return sum(x)/len(x),b[int(.025*n)],b[int(.975*n)]
sh=lambda t:'%+.2f [%+.2f, %+.2f]'%t
print('positions',len(R))
for k,n in (('m','MCTS'),('b','second Rustduck search')):
    D=[r for r in R if r[k]!=r['a']]; g=lambda r:r['J'][r[k]]-r['J'][r['a']]
    better=sum(g(r)>0 for r in D); worse=sum(g(r)<0 for r in D)
    print(f'{n}: differs in {len(D)}, judged better {better}, worse {worse}, equal {len(D)-better-worse}, by 20 cp or more: {sum(g(r)>=20 for r in D)} better, {sum(g(r)<=-20 for r in D)} worse')
    print('  always taking its move, thousandths of a point a position',sh(boot(lambda r:1000*(p(r['J'][r[k]])-p(r['J'][r['a']])))))
    print('  ideal chooser between the two',sh(boot(lambda r:1000*max(0,p(r['J'][r[k]])-p(r['J'][r['a']])))))
print('ideal chooser, MCTS minus second search',sh(boot(lambda r:1000*(max(0,p(r['J'][r['m']])-p(r['J'][r['a']]))-max(0,p(r['J'][r['b']])-p(r['J'][r['a']]))))))
loss=lambda r:1000*(p(max(r['J'].values()))-p(r['J'][r['a']])) if r['j'] in r['J'] else 1000*max(0,p(r['sj'])-p(r['J'][r['a']]))
# loss against the 27.5 M search's own score; the same for all
los=lambda r:1000*max(0,p(r['sj'])-p(r['J'][r['a']]))
for k,n in (('m','MCTS'),('b','second search')):
    A=[los(r) for r in R if r[k]!=r['a']]; B=[los(r) for r in R if r[k]==r['a']]
    d=sorted((sum(random.choice(A) for _ in A)/len(A)-sum(random.choice(B) for _ in B)/len(B)) for _ in range(4000))
    print(f'{n}: loss of the first move where they differ {sum(A)/len(A):.1f}, where they agree {sum(B)/len(B):.1f}, difference [{d[100]:.1f}, {d[3899]:.1f}]')
