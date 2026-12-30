"""Is the sampled data of this machine the data of the saved LLM runs? Scores all four candidates of
round 2 of run 0 again and compares every number, the counterexamples included, with the saved
scores. No LLM call.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 SAME_PROPOSALS=proposals_v2
    python -m reprel.rddl.same_data_check
"""

import json

from . import grid_task as gt
from . import same_loop_feedback as lf
from . import same_prompt as sp


def main() -> int:
    sp.use(lf.VERSION)
    bad = 0
    for dom in lf.DOMAINS:
        for op in gt.OPS[dom]:
            f = lf.SAVED / dom / op / lf.VERSION / "run0" / "r2"
            cands = json.loads((f / f"answer_{dom}_{op}.json").read_text())["candidates"]
            old = json.loads((f / f"scores_{dom}_{op}.json").read_text())
            new = [json.loads(json.dumps(sp.score(dom, op, c), default=list)) for c in cands]
            same = [{k: v for k, v in a.items() if k != "examples"}
                    == {k: v for k, v in b.items() if k != "examples"}
                    for a, b in zip(old, new, strict=True)]
            ex = [a.get("examples") == b.get("examples") for a, b in zip(old, new, strict=True)]
            bad += not (all(same) and all(ex))
            print(dom, op, sp.train_of(dom, op).n, "states; same scores", same,
                  "same counterexamples", ex, flush=True)
    print("SAME DATA" if not bad else f"DIFFERENT DATA in {bad} operators", flush=True)
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
