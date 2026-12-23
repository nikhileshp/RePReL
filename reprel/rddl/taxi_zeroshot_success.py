"""Strict zero-shot SUCCESS on the Taxi test sets (as bw_eval.test): the greedy policy of the
training table only; an abstract state never seen in training has no action and fails. Success
= the operator terminates (beta_o, positive terminal reward) within taxi_fewshot.MAX_STEPS.

    uv run python -m reprel.rddl.taxi_zeroshot_success --out results/taxi/runs/zero_shot/zeroshot_success.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import taxi_fewshot as tf
from .taxi_generalize import TEST_SETS, candidates, test_rows
from .taxi_propose import load_rows


def strict_success(mdp: tf.TestMDP, table: dict) -> tuple[float, float]:
    """(success, coverage) of the greedy training table on every test state."""
    nxt, covered = {}, 0
    for s in mdp.states:
        x = mdp.x[s]
        seen = [b for b in sorted(mdp.acts[s]) if (x, b) in table]
        if not seen:
            continue
        covered += 1
        b = max(seen, key=lambda b: table[(x, b)])
        nxt[s] = sorted(mdp.acts[s][b])[0][1:]
    ok = 0
    for s in mdp.states:
        cur = s
        for _ in range(tf.MAX_STEPS):
            if cur not in nxt:
                break
            s2, r, term = nxt[cur]
            if term or s2 not in mdp.x:
                ok += term and r > 0
                break
            cur = s2
    return ok / len(mdp.states), covered / len(mdp.states)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sets", default="walls_new_2p,five_2p,four_open_3p")
    ap.add_argument("--extra", default="results/taxi/runs/few_shot/fewshot_extra.json")
    ap.add_argument("--out", default="results/taxi/runs/zero_shot/zeroshot_success.json")
    a = ap.parse_args(argv)
    extra = json.loads(Path(a.extra).read_text()) if a.extra else {}
    res: dict = {}
    for op in ("pickup", "drop"):
        rows, data = load_rows(op)
        cands = {**candidates(op), **extra.get(op, {})}
        tables = {n: tf.train_values(c, rows, data) for n, c in cands.items()}
        for s in a.sets.split(","):
            if s not in TEST_SETS:
                continue
            trows, tdata = test_rows(op, s)
            for n, c in cands.items():
                succ, cov = strict_success(tf.TestMDP(c, trows, tdata), tables[n])
                res.setdefault(op, {}).setdefault(s, {})[n] = {"success": succ, "coverage": cov}
                print(op, s, n, round(succ, 3), round(cov, 3), flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
