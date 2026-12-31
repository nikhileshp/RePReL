import json,re
from reprel.rddl import same_no_feedback as nf, same_prompt as sp
from pathlib import Path
import collections
nf.sr.use("through"); D="taxifuel"
root=Path("results/studies/same_facts/proposals_v2/taxifuel")
def key(s): return (s["agent"],s["fuel"],s["station"],json.dumps(s["passengers"],sort_keys=True,default=str))
tot=collections.Counter()
for op in("pickup","drop"):
    tr=sp.train_of(D,op); idx={}
    for m in range(tr.n):
        st=tr.env.members[m][1]; v=sp.view(tr.env.dom,st)
        P=tr.env.binding(m); idx.setdefault((key(v),json.dumps(P)),[]).append(v)
    print(op,tr.n)
    for r in range(5):
        for k in(2,3):
            t=(root/op/"through"/f"run{r}"/f"r{k}"/f"prompt_taxifuel_{op}.txt").read_text()
            for line in t.splitlines():
                if not line.startswith('{"phi"'): continue
                e=json.loads(line); fs=[]
                for q in e["states"]:
                    s=q["s"]; vs=idx.get((key(s),json.dumps(q["P"])),[])
                    shown={c:n for c,n in s["next"].items() if c!="..."}
                    vs=[v for v in vs if all(v["next"].get(c)==n for c,n in shown.items())]
                    v=vs[0]; p=v["passengers"][q["P"]["P"]]; T=p["dest"] if op=="drop" or p["in_taxi"] else p["at"]
                    d=lambda a,b: sp.dist(v,a,b)._n
                    x,y=d(v["agent"],T),d(T,v["station"])
                    # can y be worked out from the shown neighbours?
                    g=collections.defaultdict(dict); 
                    for c,n in shown.items():
                        for dd,z in n.items(): g[c][z]=1; g[z][c]=1
                    def bfs(a,b):
                        D0={a:0};Q=[a]
                        for c in Q:
                            for z in g[c]:
                                if z not in D0: D0[z]=D0[c]+1;Q.append(z)
                        return D0.get(b)
                    fs.append((v["fuel"],x,y,v["fuel"]>=x,v["fuel"]>=x+y,bfs(v["agent"],T)==x,bfs(T,v["station"])==y))
                if len(fs)==2:
                    a,b=fs; shows=a[3]==b[3] and a[4]!=b[4]
                    tot[op,"pairs"]+=1; tot[op,"differ in return leg only"]+=shows
                    tot[op,"differ, and all distances visible"]+=shows and all(f[5] and f[6] for f in fs)
                    print(op,r,k,e["phi"][:140],fs,"SHOWS" if shows else "")
print(tot)
