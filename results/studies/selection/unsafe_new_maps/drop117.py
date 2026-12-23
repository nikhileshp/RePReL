"""Drop, 117 states: unsafe states and best fixed policy on training and new maps. Run from the repo root."""
import json
from pathlib import Path
from reprel.rddl.unsafe_states import *
from reprel.rddl.unsafe_states import Problem
c=json.loads(Path("results/rddl_taxi/proposer/drop/r4/answer_drop.json").read_text())["candidates"][2]
for g in("phi","psi"):
  for f in c[g]: print(g,f["name"]);print(f["code"])
for t,m in {"train":["four_open","four_w0","four_w1","four_w2"],**TAXI_TESTS}.items():
    p=taxi(c,m,{}); b=p.unsafe(); print(t,"abstract",len(np.unique(p.x)),"unsafe",len(np.unique(p.x[b])),p.ceiling_sat(max(int(layout(x)[0].sum()) for x in m)))
