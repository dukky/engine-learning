# sensitivity, and the least-squares weight of the MCTS's opinion (added when reading): judge's difference = -lead - a x search gap is not available
# for moves the search did not score alone, so the opinion is a constant: mean judged difference where they differ.
import json,random
R=[json.loads(l) for l in open('second.jsonl')]; random.seed(2)
for k in 'mb':
    x=[max(-300,min(300,r['J'][r[k]]-r['J'][r['a']])) for r in R if r[k]!=r['a']]; b=sorted(sum(random.choice(x) for _ in x)/len(x) for _ in range(4000))
    print(k,'mean cp difference where it differs %.1f [%.1f, %.1f] n=%d'%(sum(x)/len(x),b[100],b[3899],len(x)))
M=[r for r in R if r['m']!=r['a']]; both=[r for r in M if r['b']!=r['a']]
print('both differ',len(both),'same other move',sum(r['m']==r['b'] for r in both))
