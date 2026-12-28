"""Why zero-shot episodes of the picks fail in Taxi and Box World: a state whose abstract state (with
every available abstract action) never occurred in training, or another reason. No LLM calls.

    PYTHONPATH=. python results/studies/refine_prune/failures_exact.py taxi|boxworld [jobs]

Needs the exact models. Writes proposals/failures/<domain>.json: [pick, test set, shares].
"""

import functools
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

from reprel.rddl import prompt_ablation as pa
from reprel.rddl import prompt_ablation_test as pt
from reprel.rddl.zeroshot_ties import SEEDS

OUT = Path("results/studies/refine_prune/proposals").resolve()
DOM = sys.argv[1]
CANDS = pt.picks(OUT, DOM)


def rollout(choice: dict, cur: int, steps: int, rng: np.random.Generator) -> str:
    """``zeroshot_ties._rollout`` with the reason of a failure."""
    for _ in range(steps):
        moves = choice.get(cur)
        if not moves:
            return "unseen"
        cur, term, ok = moves[rng.integers(len(moves))] if len(moves) > 1 else moves[0]
        if term:
            return "done" if ok else "failed"
    return "slow"


def run_of(m: str, t: str):  # noqa: ANN201
    pt.forgiving()
    if DOM == "boxworld":
        from reprel.rddl import bw_eval as be
        from reprel.rddl import bw_eval_ours as eo
        from reprel.rddl import bw_overall as bo

        be.TESTS = [t]
        return bo.Run(
            {op: eo.ours(op, {"cand": CANDS[m][op], "round": 0, "index": 0}) for op in be.OPS},
            be.load(be.TRAIN),
            be.load(t),
        )
    from reprel.rddl import taxi_cells as tc
    from reprel.rddl import taxi_generalize as tg
    from reprel.rddl import taxi_overall as to

    tc.table_candidate = lambda op, method: CANDS[method][op]
    if not m.startswith(pa.REMOVED):
        tg.ACTIONS_KEPT.update({"pickup": lambda a, p: True, "drop": lambda a, p: True})
    tc.tp.load_rows = functools.cache(tc.tp.load_rows)
    tc.test_rows = functools.cache(tc.test_rows)
    return to.Run(("pickup", "drop"), m, t, tc.test_rows("task", t)[1]["model"])


def job(j: tuple[str, str]) -> list:
    r, how = run_of(*j), []
    choice = {s: m for s, m in r.choice.items() if m}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        how += [rollout(choice, s, r.horizon, rng) for s in r.starts]
    return [*j, {h: how.count(h) / len(how) for h in ("done", "unseen", "failed", "slow")}]


if __name__ == "__main__":
    todo = [(m, t) for t in pt.SETS[DOM] for m in CANDS]
    (OUT / "failures").mkdir(exist_ok=True)
    with mp.get_context("fork").Pool(
        int(sys.argv[2]) if len(sys.argv) > 2 else 2, maxtasksperchild=1
    ) as pool:
        res = pool.map(job, todo, chunksize=1)
    saved = json.loads((OUT / "test" / f"{DOM}.json").read_text())
    for m, t, r in res:  # the same episodes as in the test
        if abs(r["done"] - np.mean(list(saved[m][t]["zero"].values()))) > 1e-9:
            raise SystemExit(f"differs from the test: {m} {t}")
    (OUT / "failures" / f"{DOM}.json").write_text(json.dumps(res, indent=1))
    for side in (*pa.KINDS, pa.REMOVED):
        rows = [r for m, _, r in res if m.startswith(side + "_")]
        if rows:
            print(DOM, side, {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]})
