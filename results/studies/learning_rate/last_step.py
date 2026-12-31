"""Does the step that ends an operator with success get the abstract action that the zero-shot
policy prefers in that abstract state? If not, learning rewards another action than the policy takes
(RESULT.md, "Why learning hurts in Box World"). Training data only; exploratory.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python results/studies/learning_rate/last_step.py VERSION DOMAIN  # last_step/..._....json
    python results/studies/learning_rate/last_step.py table

VERSION: around and both (picks of the main rule) or through (picks of its learning curves).
"""

from __future__ import annotations

import json
import sys

import fresh_long as fl
import new_maps as nm
import numpy as np

from reprel.rddl import goal_reaching as gl
from reprel.rddl import grid_domains as gd

OUT = nm.HOME / "last_step"
CURVES = {"around": "fresh_llm-around", "through": "fresh_llm", "both": "fresh_llm-both"}
DOMAINS = ("minigrid", "dungeon", "craftworld", "goldminer", "office", "boxworld")


def check(train: object, code: object) -> dict:
    """Over the training states from which one step ends the operator with success. wrong: share in
    which no such step has a best abstract action; all_wrong: abstract states in which this holds
    for all of them. gap: smallest difference between the best and the second value there."""
    x, b = gl.groups(train, code)
    q = np.bincount(b, weights=train.row_q) / np.bincount(b)
    top = np.full(x.max() + 1, -np.inf)
    np.maximum.at(top, x[train.row_m], q[b])
    best = np.round(q[b], 9) == np.round(top[x[train.row_m]], 9)
    win = train.row_next == gd.SUCCESS
    last = np.unique(train.row_m[win])
    right = np.zeros(train.n, bool)
    right[train.row_m[win & best]] = True
    states = {}
    for a in np.unique(x[last]):
        ms = last[x[last] == a]
        v = np.unique(np.round(q[np.unique(b[x[train.row_m] == a])], 9))
        states[int(a)] = [len(ms), float((~right[ms]).mean()),
                          float(v[-1] - v[-2]) if len(v) > 1 else None]
    return {"last_states": len(last), "wrong": float((~right[last]).mean()),
            "all_wrong": sum(w == 1 for _, w, _ in states.values()), "of": len(states),
            "states": states}


def main(version: str, dom: str) -> None:
    if version == "through":
        nm.load(dom, final=True, rules=(nm.LONG_RULES["llm"],))
    else:
        fl.load_main(dom, version)
    out = {p: {op: check(nm.TRAIN[op], v.code) for op, v in vs.items()}
           for p, vs in nm.PICKS.items()}
    OUT.mkdir(exist_ok=True)
    (OUT / f"{version}_{dom}.json").write_text(json.dumps(out, indent=1))


def table() -> None:
    """Per run: the share of wrong last steps by operator, and the learning curve."""
    print("| domain, version | run | wrong last steps | curve: start | 5k | lowest | end |\\n"
          + "|---" * 7 + "|")
    for dom in DOMAINS:
        for v, part in CURVES.items():
            f, c = OUT / f"{v}_{dom}.json", nm.HOME / part / f"{dom}.json"
            if not f.exists():
                continue
            curves = json.loads(c.read_text()) if c.exists() else {}
            for p, ops in json.loads(f.read_text()).items():
                y = [[z[0] if isinstance(z, list) else z for z in r] for k, r in curves.items()
                     if k.split("|")[0] == p and k.split("|")[3] == "low"]
                m = np.mean(y, 0) if y else None
                cells = ["-"] * 4 if m is None else [f"{z:.2f}" for z in (
                    m[0], m[1], m.min(), m[-1])]
                wrong = ", ".join(f"{op} {r['wrong']:.2f}" + (" (whole state)" if r["all_wrong"]
                                  else "") for op, r in ops.items())
                print(f"| {dom}, {v} | {p.split(':')[0][3:]} | {wrong} | " + " | ".join(cells)
                      + " |")


if __name__ == "__main__":
    table() if sys.argv[1] == "table" else main(*sys.argv[1:])
