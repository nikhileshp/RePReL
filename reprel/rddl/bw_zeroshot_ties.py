"""Strict zero-shot success on the held-out Box World sets under the random and first-move tie
rules (zeroshot_ties), for the policies of ``bw_eval.train`` (least Q* loss abstract action).
bw_eval.test instead draws one move per state once (seed 0) and keeps it for the whole run.
``success_random_equal_q`` also randomises over the abstract actions that bw_eval.train scores
as equally good (same availability, Q* loss and mean Q* within EQ).

    uv run python -m reprel.rddl.bw_zeroshot_ties
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import bw_eval as be
from .bw_eval_ours import ours, select
from .zeroshot_ties import expected, tie_success

METHODS = ("ours", "dfoci", "pddl", "refined", "none")
EQ = 1e-9


def equal_actions(m: be.Method, table: dict, data: be.Data, op: str) -> dict:
    """{abstract state: every abstract action tied with the one bw_eval.train chose}."""
    members: dict[tuple, set] = defaultdict(set)
    groups: dict[tuple, dict[tuple, list]] = defaultdict(lambda: defaultdict(list))
    for key, x, i, a, j in be.rows_of(data, op):
        s = m.phi(data, i, x)
        members[s].add((key, i))
        groups[s][m.psi(data, i, x, a, j)].append((key, i, a))
    out = {}
    for s, by_b in groups.items():
        score = {b: ({(k, i) for k, i, _ in ks} != members[s],
                     max(be._loss(data, k, i, a) for k, i, a in ks),
                     float(np.mean([data.q[k].q[i][a] for k, i, a in ks])))
                 for b, ks in by_b.items()}
        best = score[table[s]]
        out[s] = {b for b, v in score.items() if v[0] == best[0]
                  and abs(v[1] - best[1]) <= EQ and abs(v[2] - best[2]) <= EQ}
    return out


def evaluate(m: be.Method, table: dict, equal: dict, data: be.Data, op: str) -> dict:
    by_state: dict[tuple, list] = defaultdict(list)
    for key, x, i, a, j in be.rows_of(data, op):
        by_state[(key, i)].append((x, a, j))
    choice, tied, seen = {}, {}, 0
    for (key, i), acts in by_state.items():
        x = acts[0][0]
        s = m.phi(data, i, x)
        if s not in table:
            continue
        seen += 1
        moves = [(m.psi(data, i, x, a, j),
                  ((key, j), bool(data.beta[key][j]) or (key, j) not in by_state,
                   bool(data.beta[key][j]))) for _x, a, j in sorted(acts)]
        choice[(key, i)] = [mv for b, mv in moves if b == table[s]]
        tied[(key, i)] = [mv for b, mv in moves if b in equal[s]]
    res = tie_success(choice, list(by_state), be.MAX_STEPS)
    res["seen"] = seen / len(by_state)
    res["success_random_equal_q"] = expected({s: mv for s, mv in tied.items() if mv},
                                             list(by_state), be.MAX_STEPS)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(be.OUT / "zeroshot_ties.json"))
    a = ap.parse_args(argv)
    train = be.load(be.TRAIN)
    tests = {n: be.load(n) for n in be.TESTS}
    res: dict = {}
    for op in be.OPS:
        for name in METHODS:
            m = ours(op, select(op)) if name == "ours" else be.builtin(name, op)
            table, _st = be.train(m, train, op)
            equal = equal_actions(m, table, train, op)
            for s, data in tests.items():
                r = evaluate(m, table, equal, data, op)
                r["success_one_draw_per_state"] = be.test(m, table, data, op)["success"]
                res.setdefault(op, {}).setdefault(s, {})[name] = r
                print(op, s, name, {k: round(v, 4) for k, v in r.items()
                                    if isinstance(v, float)}, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
