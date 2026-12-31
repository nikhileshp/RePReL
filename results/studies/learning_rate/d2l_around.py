"""D2L (greedy, optimal steps) for "around" as for "through": sizes 4 to 8 and the exact selection
of size 8, the one with the highest validation success per operator (``new_maps.picks``, "d2l-held").
The sizes 4 to 7 are selected greedily from the saved pool: no solver, no LLM call.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python results/studies/learning_rate/d2l_around.py DOMAIN    # writes d2l_around/
"""

from __future__ import annotations

import json
import sys

import new_maps as nm

from reprel.rddl import same_validate as sv
from reprel.rddl import same_validate_d2l as vd

OUT = nm.HOME / "d2l_around"
candidates = vd.candidates  # ``loop_free`` replaces it there


def use() -> None:
    vd.V = nm.base.V = "around"
    vd.out = lambda dom, op: OUT / f"{dom}_{op}.json"


def values(dom: str, name: str) -> dict:
    """The training values of a pick; ``nm.setup`` comes first. ``name``: "held" or "greedy8"."""
    cs = candidates(dom)
    p = json.loads((OUT / f"picks_{dom}.json").read_text())["held"] if name == "held" \
        else dict.fromkeys(cs, name)
    return {op: nm.values(dom, op, "d2l", cs[op][k]) for op, k in p.items()}


def main(dom: str) -> None:
    use()
    OUT.mkdir(exist_ok=True)
    for op in vd.ops(dom):
        if len(sv.read(vd.out(dom, op))) < len(vd.KS):
            vd.select(dom, op)
    _, cs = nm.setup(dom)
    nm.cases(dom)
    val = {op: {k: nm._alone((dom, "d2l", 0, op, k, c))[-1]  # noqa: SLF001
                for k, c in x.items()} for op, x in cs.items()}
    held = {op: min(x, key=lambda k, op=op, x=x: (
        -round(val[op][k][0], 2), round(val[op][k][1], 2), x[k]["uncovered"], k[-1]))
        for op, x in cs.items()}
    sv.write(OUT / f"picks_{dom}.json", {"held": held, "validation": val})
    print("PICKS", dom, held, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
