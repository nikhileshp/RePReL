"""Zero-shot and few-shot comparison on the grid domains (``grid_domains``, ``grid_methods``).

    python -m reprel.rddl.grid_run select minigrid unlock 9     # D2L at k = 9 (DLPlan, python-sat)
    python -m reprel.rddl.grid_run eval minigrid unlock [jobs]  # every tabular method
    python -m reprel.rddl.grid_run grl minigrid unlock [jobs]   # GRL (Karia & Srivastava 2022)
    python -m reprel.rddl.grid_run table

Measure: the share of start states from which the operator finishes within twice the fewest steps
(exact, ``fewest_steps``), next to the share in the fewest steps. Zero-shot, as for Taxi, Box World and
the planning domains: the available abstract action with the best mean training Q*, ties at random
(5 seeds); an abstract state not seen in training fails. Few-shot: tabular Q-learning on the test
instances for 50,000 steps from the training values (epsilon 0.1, alpha 0.1, unseen pairs at the mean
training value), 5 seeds, the greedy policy scored every 5,000 steps.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import d2l_ilp as ilp
from . import grid_domains as gd
from . import grid_methods as gm
from . import planning_d2l as d2

OUT = Path("results/grid")
SEEDS = (0, 1, 2, 3, 4)
STEPS, EVERY = 50_000, 5_000
ALPHA, EPSILON = 0.1, 0.1
N_STARTS = 200


def training(name: str, op: str) -> gm.Train:
    g = gd.grid(name)
    return gm.Train(gd.Env(g, op, g.instances(op, "train")))


def test_env(name: str, op: str, set_name: str) -> gd.Env:
    g = gd.grid(name)
    return gd.Env(g, op, g.instances(op, set_name))


def test_starts(env: gd.Env, path: Path) -> list[tuple[int, int]]:
    """N_STARTS start members with their fewest steps (saved); starts from which the operator cannot
    finish are left out."""
    if path.exists():
        saved = json.loads(path.read_text())
        return [(m, n) for m, n in saved["starts"]]
    order = np.random.default_rng(0).permutation(len(env.starts))
    out, dropped = [], 0
    for k in order:
        n = gd.fewest_steps(env, env.starts[k])
        if n is None:
            dropped += 1
            continue
        out.append((env.starts[k], n))
        if len(out) == N_STARTS:
            break
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"starts": out, "left_out": dropped, "of": len(env.starts)}))
    return out


# ------------------------------------------------------------------ D2L selection
def min_cost(train: gm.Train, p: gm.Pool, cost: list[int], seconds: float, log: Callable) -> dict:
    """D2L's weighted MaxSAT, solved as the integer program used for Taxi (``d2l_ilp``). Transitions
    that no feature of the pool separates are left out. If the optimum is not proven within
    ``seconds``, the greedy cover (which separates everything too) is returned as STOPPED."""
    code, cls = d2.unique_rows(3 * p.nz[train.row_m] + p.chg)
    key = cls * len(train.actions) + train.row_name
    u, inv = np.unique(key, return_inverse=True)
    good, bad = (np.bincount(inv, weights=w) > 0 for w in (train.row_opt, ~train.row_opt))
    mixed = good & bad
    stats = {"pool": len(cost), "transition_classes": len(u), "exact": not mixed.any(),
             "share_of_rows": float(mixed[inv].mean())}
    if mixed.all():
        return {**stats, "status": "UNSAT"}
    u, good = u[~mixed], good[~mixed]
    goal = d2.unique_rows((p.dst[train.row_next == gd.SUCCESS] != 0).astype(np.int8))[0] != 0
    live = d2.unique_rows(p.nz)[0] != 0
    args = (code[u // len(train.actions)], u % len(train.actions), good, goal, live, cost)
    cover = ilp.select(*args, deadline=1.0, skip_inseparable=True, log=log, warm_seconds=seconds)
    res = ilp.select(*args, deadline=time.time() + seconds, skip_inseparable=True, log=log)
    if res["status"] != "OPTIMUM":
        res = {**res, "chosen": cover["chosen"], "cost": cover["cost"],
               "unseparated": cover["unseparated"], "lower_bound": res["cost"]}
    if res.get("goal_states_left_out") or res.get("nongoal_states_left_out"):
        stats["exact"] = False
    res.pop("left_out", None)
    return {**stats, **res}


def select(name: str, op: str, k: int, seconds: float = 600) -> None:
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:.0f}s] {s}", flush=True)  # noqa: E731
    train = training(name, op)
    dl = gm.DL(train)
    p = gm.pool(dl, train, k, log=log)
    cost = [f.compute_complexity() for f in p.feats]
    names = [str(f) for f in p.feats]
    res: dict = {"k": k, "train_states": train.n, "pool": len(names), "pool_names": names,
                 "all_features": d2._score(train, p, list(range(len(names))))}
    path = OUT / "d2l" / f"{name}_{op}_k{k}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    log(f"all features: {res['all_features']}")

    def save(key: str, cols: list[int], extra: dict) -> None:
        r = d2._score(train, p, cols)
        res[key] = {"features": [names[c] for c in cols], "complexity": [cost[c] for c in cols],
                    "uncovered": r[0], "abstract_states": r[1], "unsafe": r[2], **extra}
        log(f"{key}: {json.dumps(res[key])}")
        path.write_text(json.dumps(res, indent=1))

    sat = min_cost(train, p, cost, seconds, log)
    if "chosen" in sat:
        save("maxsat", sat.pop("chosen"), {"maxsat": sat})
    else:
        res["maxsat"] = {"maxsat": sat}
        path.write_text(json.dumps(res, indent=1))
    save("greedy", d2.greedy(train, p, max_steps=14, log=log), {})


def main(argv: list[str]) -> int:
    if argv[0] == "select":
        select(argv[1], argv[2], int(argv[3]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
