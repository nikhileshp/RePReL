"""Does comparing across training instances find the other enemy's cell and the door's cell when the
small training problems vary more? No LLM call; the current method and its data stay as they are.

    python vary.py OPERATOR PAIRS DOORS DRAW    # one result file in vary/

PAIRS: placements per pair of enemy types (the training set has 1, which gives 2 instances each).
DOORS: how many of the 8 door cells of the small room that the agent can reach are used; 1 is the
cell of today. DRAW: which placements (0 with PAIRS=3-of-each singles is the training set itself).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from reprel.domains import dungeon as du
from reprel.rddl import abstraction as ab
from reprel.rddl import grid_domains as gd
from reprel.rddl import grid_methods as gm

CELLS = [(0, 3), (5, 2), (2, 0), (3, 5), (0, 2), (5, 3), (3, 0), (2, 5)]
MOST = 60_000  # rows; whole states are drawn


def layout(k: int) -> str:
    rows = [list(r.replace("D", "X")) for r in du.LAYOUTS["small"]]
    rows[CELLS[k][0]][CELLS[k][1]] = "D"
    du.LAYOUTS[f"small{k}"] = tuple("".join(r) for r in rows)
    return f"small{k}"


def instances(op: str, pairs: int, doors: int, draw: int) -> list:
    out, n = [], 0
    for counts, k in [((1, 0, 0), 3), ((0, 1, 0), 3), ((0, 0, 1), 3),
                      ((1, 1, 0), pairs), ((0, 1, 1), pairs), ((1, 0, 1), pairs)]:
        for s in range(k):
            # draw 0 begins with the training problems; the others use seeds of no other set
            seed = s if draw == 0 and s < (3 if sum(counts) == 1 else 1) else (
                700_000 + 1000 * draw + s)
            gd.DU_SETS["_one"] = [(layout(n % doors), counts, 1)]
            first, gd.first_seed = gd.first_seed, lambda _, seed=seed: seed
            try:
                out += gd.du_instances(op, "_one")
            finally:
                gd.first_seed = first
            n += 1
    return out


def main(op: str, pairs: int, doors: int, draw: int) -> None:
    t0, name = time.time(), f"{op}_p{pairs}_d{doors}_s{draw}"
    env = gd.Env(gd.DUNGEON, op, instances(op, pairs, doors, draw))
    t = gm.lifted_table(gm.Train(env))
    rows, psi = t.rows, list(gm.ACTION_PREDICATE)
    if len(rows) > MOST:
        states = np.array(rows.states)
        some = np.random.default_rng(0).permutation(np.unique(states))
        share = MOST / len(rows)
        keep = np.isin(states, some[: int(share * len(some))])
        rows = ab.restrict(rows, np.flatnonzero(keep).tolist())
    phi, psi, steps = ab.refine(rows, t.cols, t.phi0, psi, max_steps=14, log=lambda *_: None,
                                by_instance=False, fixed=list(gm.ACTION_PREDICATE))
    out = {"instances": len(env.instances), "all_rows": len(t.rows), "rows": len(rows),
           "phi": sorted(phi), "psi": psi, "left": ab.n_conflicting(rows, phi, psi),
           "steps": [f"{s.action} {s.column}" for s in steps], "seconds": round(time.time() - t0)}
    home = Path(__file__).parent / "vary"
    home.mkdir(exist_ok=True)
    (home / f"{name}.json").write_text(json.dumps(out, indent=1))
    print(name, {k: v for k, v in out.items() if k != "steps"}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:5]))
