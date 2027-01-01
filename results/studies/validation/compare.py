import sys,json,numpy as np
from reprel.rddl import same_validate as v
mode=sys.argv[1]; rng=np.random.default_rng(0); D={}
for d in v.TESTS:
    f=v.HOME/"test"/f"{d}_{mode}.json"
    if not f.exists(): continue
    res=v.read(f); P=v.read(v.HOME/"test"/f"{d}_{mode}_picks.json")
    g=lambda m,t:[ (r["done"] if mode=="zero" else r[-1]) for s in range(5) if (r:=res.get(f"{m}|{t}|{s}")) is not None]
    rules=sorted({k.rpartition("_")[0] for k in P})
    M={}
    for r in rules:
        a=np.array([[np.mean(g(P[f"{r}_{n}"],t) or [np.nan]) for t in v.TESTS[d]] for n in range(5)]); M[r]=a.mean(1)
        print(d,f"{r:12}",f"{a.mean():.3f}","sizes",a.mean(0).round(2),"runs",a.mean(1).round(2))
    D[d]={r:M[r]-M["now"] for r in M}
for r in next(iter(D.values())):
    if r=="now": continue
    b=np.mean([[x[r][rng.integers(0,5,5)].mean() for _ in range(10000)] for x in D.values()],0)
    print(r,"minus now",{d:round(float(x[r].mean()),3) for d,x in D.items()},"mean",round(float(np.mean([x[r].mean() for x in D.values()])),3),np.quantile(b,[.025,.975]).round(3))
