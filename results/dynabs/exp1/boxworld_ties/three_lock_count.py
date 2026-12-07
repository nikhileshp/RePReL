"""Box World with three locks (not built): states of the fixed-colour enumeration on 6x6 and 7x7,
and reset failures over 300 seeds. Output: three_lock_count.txt. Run from the repository root:
    PYTHONHASHSEED=0 uv run python results/dynabs/exp1/boxworld_ties/three_lock_count.py
"""
import time, numpy as np
from reprel.domains.boxworld import BoxWorldDomain
from reprel.domains.boxworld_adapter import BoxWorldAdapter
for n in (6,7):
    d=BoxWorldDomain(goal_length=3,size=n,fixed_colours=True)
    bad=0
    for s in range(300):
        try: d.reset(np.random.default_rng(s))
        except RuntimeError: bad+=1
    t=time.time(); k=sum(1 for _ in BoxWorldAdapter(d).enumerate_states())
    print(n,"three locks: states",k,"enumerated in",round(time.time()-t,1),"s; reset failures of 300:",bad)
