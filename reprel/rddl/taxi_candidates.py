"""Strict zero-shot success of every Taxi proposer candidate (candidate_report).

    uv run python -m reprel.rddl.taxi_candidates --jobs 6
    # -> results/taxi/runs/zero_shot/candidates_zeroshot.{json,md}, candidates_{size,unsafe}_vs_success.png
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections import defaultdict

from . import taxi_fewshot as tf
from . import taxi_propose as tp
from .candidate_report import report, unsafe_moves
from .taxi_exact import OUT
from .taxi_generalize import test_rows
from .taxi_zeroshot_ties import SETS, SIX, evaluate

DATA: dict = {}  # op -> (training rows, {set: rows}); filled before the workers fork


def _short(r: dict) -> dict:
    return {"success": r["success_random"], **{k: r[k] for k in (
        "success_random_per_seed", "success_first_move", "success_random_equal_q", "coverage")}}


def one(job: tuple) -> dict:
    op, rnd, k, cand, selected = job
    (rows, data), tests = DATA[op]
    sc = tp.score(op, cand, rows, data)
    if "error" in sc:
        raise ValueError(f"{op} r{rnd}c{k}: {sc['error']}")
    q = tf.train_values(cand, rows, data)
    mdp = tf.TestMDP(cand, rows, data)
    optimal: dict = defaultdict(set)
    for i, _p, act, key in rows:
        qs, v = data["q"][key].q[i], tp.view(data["model"].states[i]) if act.startswith("move") else None
        if max(qs.values()) - qs[act] <= tf.TOL:
            to = tp.action_view(act)["to"] if v else None
            optimal[(key, i)].add((to[0] - v["taxi"][0], to[1] - v["taxi"][1]) if v else act.split("(")[0])
    return {"op": op, "round": rnd, "index": k, "selected": selected,
            **{f: sc[f] for f in ("abstract_states", "abstract_actions", "unsafe", "mean_dev")},
            "unsafe_dir": unsafe_moves(mdp.x, optimal),
            "train_success": evaluate(mdp, q)["success_random"],
            "sets": {s: _short(evaluate(tf.TestMDP(cand, *t), q)) for s, t in tests.items()}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args(argv)
    rows = []
    for op in ("pickup", "drop"):
        DATA.clear()
        DATA[op] = (tp.load_rows(op), {s: test_rows(op, s) for s in SETS + SIX})
        root = OUT / "proposals/main" / op
        sel = json.loads((root / f"selected_{op}.json").read_text())
        jobs = [(op, int(f.parent.name[1:]), k, c,
                 (int(f.parent.name[1:]), k) == (sel["round"], sel["index"]))
                for f in root.glob(f"r*/answer_{op}.json")
                for k, c in enumerate(json.loads(f.read_text())["candidates"])]
        with mp.get_context("fork").Pool(a.jobs) as pool:
            for r in pool.imap_unordered(one, jobs, chunksize=1):
                rows.append(r)
                print(op, f"r{r['round']}c{r['index']}", r["abstract_states"], r["unsafe"],
                      round(r["train_success"], 3),
                      {s: round(v["success"], 3) for s, v in r["sets"].items()}, flush=True)
    rows.sort(key=lambda r: (r["op"] != "pickup", r["round"], r["index"]))
    report(rows, OUT / "runs/zero_shot", "Taxi: every proposer candidate, strict zero-shot")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
