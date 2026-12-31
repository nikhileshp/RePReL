import copy, json, sys
import multiprocessing as mp, numpy as np
from collections import Counter, defaultdict
from reprel.rddl import same_no_feedback as n, same_no_loops as nl, same_validate as sv, same_d2l_slack as sd, grid_run as gr, grid_task as gt
D,OP="dungeon","attack_enemy"
PEND={"name":"other_ready","code":"""def f(s, P):
    k = 0
    for q in s['enemy']:
        z = s['enemy'][q]
        c = z['at']
        if q != P['E'] and c is not None and not z['dead'] and z['agitated'] and s['agent'] in s['next'].get(c, {}).values():
            k += 1
    return min(k, 1)"""}
sd.setup(D); n.sr.use(n.VERSION); nl.data(D,OP)
train=nl.data(D,OP)[0]
look=gr.gm if 0 else None
pend=n.sp.gp.candidate_code({"phi":[PEND],"psi":[]})
P1=np.array([int('1' in str(pend(train.env,m)[0])) for m in range(train.n)])
print("training states",train.n,"with another agitated enemy next to the agent",round(float(P1.mean()),3))
sv.TRAIN[OP]=gr.training(D,OP); env=gr.test_env(D,OP,sv.VALIDATION[D]); n.CASES[OP]=env,gr.test_starts(env,sv.HOME/"validation"/f"starts_{D}_{OP}.json"),gt.HORIZON
def one(j):
    s,r,h=j; code=n.sp.gp.candidate_code(h["cand"])
    seen=defaultdict(set)
    for m in range(train.n): seen[code(train.env,m)[0]].add(int(P1[m]))
    tells=all(len(v)==1 for v in seen.values())      # abstract state decides it
    j0=nl.judge(D,OP,h["cand"]); acts=Counter(e["states"][0]["action taken"].split("(")[0] if e["loop"]==1 else ("cycle" if e["loop"] else "fail") for e in j0["examples"])
    v0=n._validate((D,r,OP,h))[1]["done"]
    g=copy.deepcopy(h); g["cand"]["phi"].append(PEND); j1=nl.judge(D,OP,g["cand"]); v1=n._validate((D,r,OP,g))[1]["done"]
    return s,r,sv.cid(h),tells,round(v0,3),round(j0["lost"],3),dict(acts),round(v1,3),round(j1["lost"],3),j0["abstract_states"],j1["abstract_states"]
jobs=[(s,r,h) for s in ("none","feedback","loops") for r in range(5) for h in n.history(s,D,OP,r) if n.works(h) and (h["round"]>1 or s=="feedback")]
with mp.get_context("fork").Pool(8) as p: out=p.map(one,jobs,chunksize=1)
json.dump(out,open(sys.argv[1],"w"))
for s in ("none","feedback","loops"):
    for lab,f in (("r1",lambda c:c.startswith("r1")),("r2-3",lambda c:not c.startswith("r1"))):
        x=[o for o in out if o[0]==s and f(o[2])]
        if x: print(s,lab,len(x),"| tells",sum(o[3] for o in x),"| tells&good",sum(o[3] and o[4]>.98 for o in x),"| tells not&good",sum((not o[3]) and o[4]>.98 for o in x),"| good",sum(o[4]>.98 for o in x),"| defend loop among bad",sum(o[4]<=.98 and "defend" in o[6] for o in x),"of",sum(o[4]<=.98 for o in x),"| bad&no tell fixed by the feature",sum(o[4]<=.98 and not o[3] and o[7]>.98 for o in x),"of",sum(o[4]<=.98 and not o[3] for o in x))
for o in out:
    if o[0]=="loops": print(o[1:])
