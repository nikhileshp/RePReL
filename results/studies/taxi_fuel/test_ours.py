import sys,json; sys.path.insert(0,"results/studies/taxi_fuel")
import multiprocessing as mp, time
from pathlib import Path
from validate_ours import *
import numpy as np
val=json.load(open(F))
def pick(op,n):
    def held(h):
        r=val[f"{n}|{op}|{sv.cid(h)}"]; return -round(r["done"],2),round(r["unseen"],2),*nf.pl.RULES[""](h["result"])
    hs=hist(op,n)
    for h in hs: h["result"]["growth"]={"new":h["result"].get("new",0)}
    return min(hs,key=held)
if __name__=="__main__":
    t=sys.argv[1]; J=int(sys.argv[2]); f=Path(f"results/studies/taxi_fuel/ours/test_{t.removesuffix(' fresh').replace(' ','_')}.json"); sr.use("through"); t0=time.time()
    P={n:{op:pick(op,n) for op in("pickup","drop")} for n in range(5)}
    gt.STARTS={t:gt.saved_starts(D,t)}; gt.VALUES={}
    for op in("pickup","drop"):
        T=gr.training(D,op)
        for n in P: gt.VALUES[f"r{n}",op]=gr.Values(T,sv.sp.gp.candidate_code(P[n][op]["cand"]))
    print({n:{o:(sv.cid(h),h["result"]["unsafe"]) for o,h in p.items()} for n,p in P.items()})
    res=sv.read(f); todo=[(f"r{n}",D,t,"zero",s) for s in gr.SEEDS for n in P if f"r{n}|{s}" not in res]
    with mp.get_context("fork").Pool(J) as p:
        for (m,_,_,_,s),r in p.imap_unordered(nf._per_map,todo): res[f"{m}|{s}"]=r; sv.write(f,res)
    print(t,[round(float(np.mean([res[f"r{n}|{s}"][0] for s in gr.SEEDS])),2) for n in P],round(time.time()-t0),flush=True)
