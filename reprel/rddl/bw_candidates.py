"""Strict zero-shot success of every Box World proposer candidate (candidate_report), under the
policy rule ``bw_zeroshot_ties.best_available``.

    uv run python -m reprel.rddl.bw_candidates --jobs 4
    # -> results/boxworld/runs/zero_shot/candidates_zeroshot.{json,md}, candidates_*_vs_success.png
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from collections import defaultdict

from . import bw_eval as be
from .bw_eval_ours import candidates, ours, select, solves
from .bw_zeroshot_ties import best_available
from .candidate_report import report, unsafe_moves

DATA: dict[str, be.Data] = {}  # filled before the workers fork


def _short(r: dict) -> dict:
    return {"success": r["success_random"], **{k: r[k] for k in (
        "success_random_per_seed", "success_first_move", "success_random_equal_q", "coverage")}}


def one(job: tuple) -> dict:
    op, h, selected = job
    m, sc = ours(op, h), h["result"]
    train = DATA[be.TRAIN]
    q = be.q_init(m, train, op)
    xs, optimal = {}, defaultdict(set)
    for key, x, i, a, _j in be.rows_of(train, op):
        if (key, i) not in xs:
            xs[(key, i)] = m.phi(train, i, x)
        if be._loss(train, key, i, a) <= be.TOL:
            optimal[(key, i)].add(be._move(train.view(i), a))
    return {"op": op, "round": h["round"], "index": h["index"], "selected": selected,
            "excluded": solves(h["cand"]),
            **{f: sc[f] for f in ("abstract_states", "abstract_actions", "unsafe", "mean_dev")},
            "unsafe_dir": unsafe_moves(xs, optimal),
            "train_success": best_available(m, q, train, op)["success_random"],
            "sets": {s: _short(best_available(m, q, DATA[s], op)) for s in be.TESTS}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    DATA.update({n: be.load(n) for n in (be.TRAIN, *be.TESTS)})
    jobs = []
    for op in be.OPS:
        sel = select(op)
        jobs += [(op, h, (h["round"], h["index"]) == (sel["round"], sel["index"]))
                 for h in candidates(op)]
    with mp.get_context("fork").Pool(a.jobs) as pool:
        rows = []
        for r in pool.imap(one, jobs, chunksize=1):
            rows.append(r)
            print(r["op"], f"r{r['round']}c{r['index']}", r["abstract_states"], r["unsafe"],
                  round(r["train_success"], 3),
                  {s: round(v["success"], 3) for s, v in r["sets"].items()}, flush=True)
    report(rows, be.OUT / "runs/zero_shot", "Box World: every proposer candidate, strict zero-shot")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
