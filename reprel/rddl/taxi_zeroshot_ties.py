"""Strict zero-shot success on the Taxi test sets under the random and first-move tie rules
(zeroshot_ties): the greedy policy of the training table, an unseen abstract state fails.

Rows: the abstractions of taxi_zeroshot_success, the round-6 Max-SAT selections and the D2L
k=5 / k=9 tables (no BFS features). ``success_random_equal_q`` also randomises over abstract
actions whose training value is equal (within EQ), a check that the first-in-order choice
between those does not matter.

    uv run python -m reprel.rddl.taxi_zeroshot_ties [--groups tables,maxsat,d2l_k5,d2l_k9]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import taxi_d2l as td
from . import taxi_d2l_maxsat as mx
from . import taxi_fewshot as tf
from . import taxi_propose as tp
from .taxi_exact import OUT
from .taxi_generalize import candidates, test_rows
from .zeroshot_ties import expected, tie_success

SETS = ("walls_new_2p", "five_2p", "four_open_3p")
SIX = ("six_open_2p", "six_walls_2p")  # candidates and tables only (no D2L features there)
EQ = 1e-9


def choices(mdp: tf.TestMDP, table: dict) -> tuple[dict, dict]:
    """The moves of the best available abstract action per covered state; those of every tied one."""
    choice, equal = {}, {}
    for s in mdp.states:
        x = mdp.x[s]
        seen = [b for b in sorted(mdp.acts[s]) if (x, b) in table]
        if not seen:
            continue
        best = max(table[(x, b)] for b in seen)

        def moves(bs: list) -> list:
            # leaving the operator's states without beta_o ends the rollout as a failure
            return [(s2, t or s2 not in mdp.x, bool(t and r > 0))
                    for b in bs for _a, s2, r, t in sorted(mdp.acts[s][b])]

        choice[s] = moves([next(b for b in seen if table[(x, b)] == best)])
        equal[s] = moves([b for b in seen if table[(x, b)] >= best - EQ])
    return choice, equal


def evaluate(mdp: tf.TestMDP, table: dict) -> dict:
    choice, equal = choices(mdp, table)
    res = tie_success(choice, mdp.states, tf.MAX_STEPS)
    res["success_random_equal_q"] = expected(equal, mdp.states, tf.MAX_STEPS)
    return res


def tables(op: str):  # noqa: ANN201
    rows, data = tp.load_rows(op)
    extra = json.loads((OUT / "runs/few_shot/fewshot_extra.json").read_text()).get(op, {})
    cands = {**candidates(op), **extra}
    q = {n: tf.train_values(c, rows, data) for n, c in cands.items()}
    for s in SETS + SIX:
        trows, tdata = test_rows(op, s)
        for n, c in cands.items():
            yield s, n, evaluate(tf.TestMDP(c, trows, tdata), q[n])


def maxsat(op: str):  # noqa: ANN201
    mx.OPTS["sel"] = "sel_nobfs"
    rows, data, look, tests = mx._setup(op, Path(mx.ROOT), "chg", list(SETS))
    for phi in mx.PHIS:
        cand, fns = look.cand(phi, "chg")
        with td._patched(fns):
            q = tf.train_values(cand, rows, data)
            for s, (trows, tdata) in tests.items():
                yield s, f"D2L Max-SAT round 6, {phi}", evaluate(
                    tf.TestMDP(cand, trows, tdata), q)


def d2l(op: str, k: int):  # noqa: ANN201
    """As taxi_d2l.run_fewshot: psi = action name + move offset, all / greedy features."""
    td.NO_BFS["on"] = True
    root = td.GHN_TAXI / f"rddl4x4_k{k}"
    d = root / op
    names, _comp, mat = td.read_matrix(d)
    gcols = td.grl_features(d, names)
    fnames = [names[c] for c in gcols]
    rows, data = tp.load_rows(op)
    look = td.Lookup()
    look.add(td.state_table(d, mat[:, gcols]), data, td.GRLParams(d, data, len(gcols)))
    sc = json.loads((OUT / f"abstractions/d2l_k{k}_nobfs" / op / "scores.json").read_text())
    reps = {"all": td.kept_positions(names, gcols),
            "greedy": [fnames.index(n) for n in sc["greedy_subsets"]["dir"]]}
    q = {}
    for rep, pos in reps.items():
        cand, fns = look.cand(pos, "dir")
        with td._patched(fns):
            q[rep] = tf.train_values(cand, rows, data)
    for s in SETS:
        t = root / f"test_{s}" / op
        trows, tdata = test_rows(op, s)
        look.add(td.state_table(t, np.load(t / "grl_values.npy")), tdata,
                 td.GRLParams(t, tdata, len(gcols)))
        for rep, pos in reps.items():
            cand, fns = look.cand(pos, "dir")
            with td._patched(fns):
                mdp = tf.TestMDP(cand, trows, tdata)
            yield s, f"D2L k={k} {rep} ({len(pos)} features)", evaluate(mdp, q[rep])


GROUPS = {"tables": tables, "maxsat": maxsat, "d2l_k5": lambda op: d2l(op, 5),
          "d2l_k9": lambda op: d2l(op, 9)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--ops", default="pickup,drop")
    ap.add_argument("--out", default=str(OUT / "runs/zero_shot/zeroshot_ties.json"))
    a = ap.parse_args(argv)
    path = Path(a.out)
    for group in a.groups.split(","):
        for op in a.ops.split(","):
            for s, name, r in GROUPS[group](op):
                res = json.loads(path.read_text()) if path.exists() else {}
                res.setdefault(op, {}).setdefault(s, {})[name] = r
                path.write_text(json.dumps(res, indent=1))
                print(op, s, name, {k: round(v, 4) for k, v in r.items()
                                    if isinstance(v, float)}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
