"""Q-learning without abstraction, from scratch (PLAN.md, second addendum).

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python results/studies/learning_rate/ground.py choose DOMAIN [jobs]
    python results/studies/learning_rate/ground.py final DOMAIN SETTING [jobs]
"""

from __future__ import annotations

import sys

import new_maps as nm

from reprel.rddl import grid_task as gt
from reprel.rddl import same_exact as se
from reprel.rddl import same_run as sr

SETTINGS = ("0.1", "shrink", "1")


def main(cmd: str, dom: str, *a: str) -> int:
    exact = dom in nm.EXACT
    (se if exact else sr).use(nm.base.V)
    # ``grid_task.Ground``: entry 16 * member + action; a member is an operator call and a state
    nm.PICKS["ground"] = {op: gt.Ground() for op in (se.OPS[dom] if exact else gt.OPS[dom])}
    if cmd == "choose":
        nm.run(dom, "ground_validation", (nm.VALIDATION[dom],),
               [(c, "scratch") for c in SETTINGS], range(3), int(a[0]) if a else 4)
    else:
        nm.run(dom, "ground_final", nm.TESTS[dom], [(a[0], "scratch")], range(5),
               int(a[1]) if len(a) > 1 else 4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
