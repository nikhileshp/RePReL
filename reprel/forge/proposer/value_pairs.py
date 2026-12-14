import sys, json
from collections import defaultdict
sys.path.insert(0,'reprel/forge/proposer')
import grouped; grouped.patch()
import propose
from reprel.scripts.largo_learn import make_instance
from reprel.scripts.largo_run import collect
spec=json.load(open(sys.argv[1]))['pickup']; k=int(sys.argv[2]) if len(sys.argv)>2 else 4
problem=make_instance('taxi',3)
t=collect(problem,15000,0,cap=True)['pickup']
cols=propose.spec_columns(problem,'pickup',spec)
oth=propose.base_columns(problem,'pickup')[grouped.NAME]
from reprel.largo.table import ACTION, REWARD, TERMINATED
D=lambda key,c: t._coders[key].values()[c]
groups=defaultdict(list)
for i,ok in enumerate(t.in_scope):
    if not ok: continue
    s,b=t.states[i],t.bindings[i]
    key=tuple(c.fn(s,b) for c in cols)+(str(D(ACTION,t.actions[i])),)
    groups[key].append((D(REWARD,t.rewards[i]),str(D(TERMINATED,t.outcomes[i])),i))
bad=[(key,v) for key,v in groups.items() if len({(round(r,3),o) for r,o,_ in v})>1]
print("groups",len(groups),"conflicting",len(bad),"rows in them",sum(len(v) for _,v in bad))
out=[]
for key,v in bad[:k]:
    seen={}
    for r,o,i in v:
        seen.setdefault((round(r,2),o),i)
    ex=[{"R":r,"beta":o,"others(Q)":oth.fn(t.states[i],t.bindings[i])} for (r,o),i in list(seen.items())[:2]]
    out.append({"action":key[-1],"same values":{c.name:key[j] for j,c in enumerate(cols)},"rows":ex})
print(json.dumps(out,indent=1,default=str))
