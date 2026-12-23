"""D-FOCI and the DBN stages as stage-2 candidates, scored like the proposer's candidates.

Each abstraction is written as (phi, psi) code over the same state view as the proposer
(``taxi_propose.VIEW``) and scored with ``taxi_propose.score`` on the same rows (four_walls_2p,
actions kept after pruning), so the numbers compare directly with the Haiku and D2L rows.

  - No abstraction: the ground state and the ground action (move offset = target cell).
  - D-FOCI (Kokel et al. ICAPS 2021, reprel/dfoci/taxi.yaml): pickup(P) at(taxi), at(P),
    in(P,taxi); drop(P) at(taxi), in(P,taxi), dest(P), delivered(P); both with wall(L,Dir) at
    the taxi's cell; psi = move(Dir).
  - PDDL init DBN no refinement: stage "initial" of taxi_stages (psi = name, moves not told apart).
  - PDDL init DBN + refinement: stage "prune+refine" of taxi_stages (map-specific: absolute cells).

    uv run python -m reprel.rddl.taxi_baselines --out results/taxi/abstractions/baselines
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .taxi_propose import load_rows, score

TAXI = 'def f(s, P):\n    return s["taxi"]'
AT_P = 'def f(s, P):\n    return s["passengers"][P]["at"]'
DEST = 'def f(s, P):\n    return s["passengers"][P]["dest"]'
IN_P = 'def f(s, P):\n    return s["passengers"][P]["in_taxi"]'
DELIVERED = 'def f(s, P):\n    return s["passengers"][P]["delivered"]'
WALLS = ('def f(s, P):\n    r, c = s["taxi"]\n'
         '    return tuple((r + i, c + j) in s["free"] for i, j in ((-1, 0), (1, 0), (0, -1), (0, 1)))')
# wall(Location,Dir) as refinement chose it: the whole wall layout (which map), not the walls
# around the taxi's cell.
LAYOUT = ('def f(s, P):\n    n, m = s["size"]\n'
          '    return tuple((r, c) in s["free"] for r in range(n) for c in range(m))')
# No abstraction: the whole ground state (every passenger, the taxi, the map).
GROUND = ('def f(s, P):\n    ps = s["passengers"]\n'
          '    return (P, s["size"], s["taxi"], tuple(sorted(s["free"])),\n'
          '            tuple((p, ps[p]["at"], ps[p]["dest"], ps[p]["in_taxi"], ps[p]["delivered"])'
          ' for p in sorted(ps)))')
MOVE_DIR = ('def g(s, P, a):\n    if a["name"] != "move":\n        return (0, 0)\n'
            '    r, c = s["taxi"]\n    return (a["to"][0] - r, a["to"][1] - c)')


def feats(**codes: str) -> list[dict]:
    return [{"name": n, "code": c} for n, c in codes.items()]


CANDIDATES = {
    "pickup": {
        "No abstraction": {"phi": feats(ground=GROUND), "psi": feats(move_dir=MOVE_DIR)},
        "D-FOCI": {"phi": feats(at_taxi=TAXI, at_P=AT_P, in_P=IN_P, wall=WALLS),
                   "psi": feats(move_dir=MOVE_DIR)},
        "PDDL init DBN no refinement": {"phi": feats(at_P=AT_P, at_taxi=TAXI, delivered_P=DELIVERED,
                                                     in_P=IN_P), "psi": []},
        "PDDL init DBN + refinement": {"phi": feats(at_P=AT_P, at_taxi=TAXI, wall=LAYOUT),
                                       "psi": feats(move_dir=MOVE_DIR)},
    },
    "drop": {
        "No abstraction": {"phi": feats(ground=GROUND), "psi": feats(move_dir=MOVE_DIR)},
        "D-FOCI": {"phi": feats(at_taxi=TAXI, in_P=IN_P, dest_P=DEST, delivered_P=DELIVERED,
                                wall=WALLS), "psi": feats(move_dir=MOVE_DIR)},
        "PDDL init DBN no refinement": {"phi": feats(at_taxi=TAXI, dest_P=DEST, in_P=IN_P),
                                        "psi": []},
        "PDDL init DBN + refinement": {"phi": feats(at_taxi=TAXI, dest_P=DEST, wall=LAYOUT),
                                       "psi": feats(move_dir=MOVE_DIR)},
    },
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for op, cands in CANDIDATES.items():
        rows, data = load_rows(op)
        res = {name: {"cand": c, "result": score(op, c, rows, data)} for name, c in cands.items()}
        (out / f"scores_{op}.json").write_text(json.dumps(res, indent=1, default=list))
        for name, r in res.items():
            print(op, name, {k: v for k, v in r["result"].items() if k != "examples"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
