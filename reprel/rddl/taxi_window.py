"""Bounded local map around the taxi as the state abstraction (Nick, Dec 21: "use bounded maps").

phi_r(s, P) = (offset to the target clipped to [-(r+1), r+1], free/blocked of every cell within
Chebyshev radius r of the taxi; outside the map = blocked). The target is P's cell (pickup) or P's
destination (drop). psi = move offset. Fixed-size for a given r: the number of values does not
depend on the map. Scored on the training rows (taxi_propose.score) and zero-shot on every built
test set (taxi_generalize), like the other rows.

    uv run python -m reprel.rddl.taxi_window --radii 1 2 3 --out results/taxi/abstractions/window
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import taxi_exact as tx
from .taxi_baselines import MOVE_DIR
from .taxi_generalize import TEST_SETS, policy, test_rows, transfer
from .taxi_propose import load_rows, score

TARGET = {"pickup": 'p = s["passengers"][P]["at"]', "drop": 'p = s["passengers"][P]["dest"]'}


def window_candidate(op: str, r: int) -> dict:
    code = (
        "def f(s, P):\n"
        f"    {TARGET[op]}\n"
        '    tr, tc = s["taxi"]\n'
        f"    k = {r + 1}\n"
        "    off = (max(-k, min(k, p[0] - tr)), max(-k, min(k, p[1] - tc)))\n"
        f"    win = tuple((tr + i, tc + j) in s[\"free\"] for i in range(-{r}, {r + 1})"
        f" for j in range(-{r}, {r + 1}) if (i, j) != (0, 0))\n"
        "    return (off, win)"
    )
    return {"phi": [{"name": f"window_r{r}", "code": code}],
            "psi": [{"name": "move_dir", "code": MOVE_DIR}]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--radii", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", default=str(tx.OUT / "abstractions/window"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sets = [s for s in TEST_SETS if (tx.OUT / f"models/gen_{s}" / "model.pkl").exists()]
    for op in ("pickup", "drop"):
        rows, data = load_rows(op)
        tests = {s: test_rows(op, s) for s in sets}
        report = {}
        for r in a.radii:
            cand = window_candidate(op, r)
            train = {k: v for k, v in score(op, cand, rows, data).items() if k != "examples"}
            pi = policy(cand, rows, data)
            res = {"cand": cand, "train": train, "tests": {}}
            print(op, f"r={r}", "train", train, flush=True)
            for s, (trows, tdata) in tests.items():
                t = transfer(cand, pi, trows, tdata)
                sc = score(op, cand, trows, tdata)
                t.update({"test_abstract_states": sc.get("abstract_states"),
                          "test_unsafe": sc.get("unsafe")})
                res["tests"][s] = t
                print(op, f"r={r}", s, {k: (round(v, 4) if isinstance(v, float) else v)
                                        for k, v in t.items()}, flush=True)
            report[f"r{r}"] = res
        (out / f"window_{op}.json").write_text(json.dumps(report, indent=1, default=list))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
