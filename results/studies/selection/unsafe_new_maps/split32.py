"""Pickup, 21 states split on the training maps into 32: unsafe states on new maps. tree.py is copied from
rddl-taxi-pc reprel/rddl/taxi_coarse_to_fine.py. Run from the repo root."""
import json,math,subprocess
from collections import Counter
from pathlib import Path
import numpy as np
from reprel.rddl.unsafe_states import *
from reprel.rddl import locality
exec(open('results/selection/unsafe_new_maps/tree.py').read())
TR=["four_open","four_w0","four_w1","four_w2"]
c=json.loads(Path("results/rddl_taxi/proposer/pickup/r1/answer_pickup.json").read_text())["candidates"][3]
ids={}
def feats(names):
    ms=[layout(n) for n in names]; R=locality.Rows([m for m,_ in ms],[g for _,g in ms])
    out=[]
    for i in range(len(R)):
        a,b=int(R.dr[i]),int(R.dc[i])
        out.append((0,0,0,0,None,None,None,None) if a==b==0 else (int(np.sign(a)),int(np.sign(b)),min(abs(a),2),min(abs(b),2),*(bool(R.free(*d)[i]) for d in DIRS)))
    return out
tr=taxi(c,TR,ids); F=feats(TR); opt={i:frozenset(np.nonzero(tr.opt[i])[0].tolist()) for i in range(tr.n)}
trees={}
for x in np.unique(tr.x):
    mem=[i for i in range(tr.n) if tr.x[i]==x]; trees[x]=grow(mem,dict(enumerate(F)),opt)
tab={}
def split(p,f): return np.array([tab.setdefault((p.x[i],leaf(trees.get(p.x[i]),f[i])),len(tab)) for i in range(p.n)])
print('train abstract',len(np.unique(split(tr,F))))
for t,m in TAXI_TESTS.items():
    p=taxi(c,m,ids); p.x=split(p,feats(m)); b=p.unsafe()
    print(t,len(np.unique(p.x)),'unsafe',len(np.unique(p.x[b])),p.ceiling_sat(max(int(layout(x)[0].sum()) for x in m))['ceiling'])
d=json.loads(subprocess.check_output(["git","show","origin/rddl-taxi-pc:results/rddl_taxi/fewshot_picks.json"])); cp=d['checkpoints']
for s,v in d['curves']['drop'].items():
    for k,x in v.items():
        if '117' in k and 'only' not in s:
            a=np.array(x['warm'],float); print(s,k,'40-50k',round(a[:,40:].mean(),3),'per seed',a[:,40:].mean(1).round(2), 'cold',round(np.array(x['cold'],float)[:,40:].mean(),3))
