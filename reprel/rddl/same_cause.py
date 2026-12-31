"""No loops feedback that also shows why the agent takes the action that starts a loop
(results/studies/loop_cause/PLAN.md): Dungeon World, rounds 2 and 3, at most 20 Haiku calls.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1
    python -m reprel.rddl.same_cause show dungeon OP RUN   # the prompt of round 2, no LLM
    python -m reprel.rddl.same_cause run [jobs]
"""

from __future__ import annotations

import sys
from pathlib import Path

from . import same_no_feedback as nf
from . import same_no_loops as nl

DOMAIN = "dungeon"


def use() -> None:
    nl.CAUSE, nl.MOST = True, 20
    nl.HOME = Path("results/studies/loop_cause")
    nl.OUT = nl.HOME / "proposals"
    nf.OPS = {DOMAIN: nf.OPS[DOMAIN]}


if __name__ == "__main__":
    use()
    if sys.argv[1] not in ("show", "run"):
        raise SystemExit(__doc__)
    raise SystemExit(nl.main(sys.argv[1:]))
