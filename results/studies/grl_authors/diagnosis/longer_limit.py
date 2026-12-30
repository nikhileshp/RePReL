# ruff: noqa: E402, E501, E701, E702, I001
"""Zero-shot with 2 and with 10 times the plan's steps, and random actions with 10 times (30 starts per test set).

PYTHONPATH=. python results/studies/grl_authors/diagnosis/longer_limit.py DOMAIN (operators|whole)"""
import random
import sys
import tempfile
import time
from pathlib import Path
import torch; torch.set_num_threads(1)
from reprel.rddl import grl_authors as g
name,mode=sys.argv[1:3]; src=g.source(name); t0=time.time()
class R:
    def best(self,env,m): return list(range(len(env.rows(m))))
with tempfile.TemporaryDirectory() as d:
    st={o:g.Setup(name,o,"through",Path(d)/o) for o in g.ops(name,mode)}
    tests={t:(src.test(mode,t),src.starts(t)) for t in src.sets}
    for t,(task,s) in tests.items():
        s=random.Random(0).sample(s,min(30,len(s))); s5=[(k,x,5*n) for k,x,n in s]
        print(name,mode,t,"random",g.gt.score(task,{o:R() for o in st},[(task.enter(k,x),n) for k,x,n in s5],(0,))["done"],flush=True)
    for seed in range(5):
        for t,(task,s) in tests.items():
            s=random.Random(0).sample(s,min(30,len(s))); s5=[(k,x,5*n) for k,x,n in s]
            L={o:g.Learner(x,g.network(x,g.feature_file(name,o,"through"),seed),task.envs[o],g.CONFIG) for o,x in st.items()}
            g.load(L,Path(f"results/studies/grl_authors/nets/through/{name}_{mode}_s{seed}.pt"))
            print(name,mode,t,seed,src.score(task,L,s,seed)["done"],src.score(task,L,s5,seed)["done"],round(time.time()-t0),flush=True)
