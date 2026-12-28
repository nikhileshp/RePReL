"""Few-shot learning that splits the LLM's abstract states on the new map, whole task.

    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_online_split tune [jobs]
    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_online_split run <tau> [jobs]
    python -m reprel.rddl.taxi_online_split table

The learner of ``taxi_overall``, started from the picks "6_least". Every CHECK steps an abstract
state is split when the mean return that followed greedy moves differs by more than tau between
two sides of a question, each seen MIN_VISITS times. The questions are about the variables of the
original state that the features leave out: "row (or column) of the taxi (or of the operator's
goal) <= v". Both parts start from the parent's values. Only the agent's own experience is used.
"random" splits when the rule would, but by any question with enough visits.

``tune`` picks tau on the two walled maps of the earlier test (five_2p, six_walls_2p); ``run``
uses the eight maps of ``taxi_new_maps``.
"""

from __future__ import annotations

import copy
import json
import multiprocessing as mp
import random
import sys
from collections import defaultdict
from functools import lru_cache
from statistics import mean

from . import taxi_cells as tc
from . import taxi_exact as tx
from . import taxi_fewshot as tf
from . import taxi_new_maps as nm
from . import taxi_overall as to
from .proposal_picks import RUNS
from .taxi_generalize import view

OPS = ("pickup", "drop")
CHECK, MIN_VISITS = 1_000, 20  # as taxi_coarse_to_fine
TAUS, DEV = (1.0, 0.5, 0.25), ("five_2p", "six_walls_2p")
DIR = nm.DIR.parent / "online_split"


def questions(run: to.Run, model) -> dict[int, tuple]:  # noqa: ANN001
    """State -> row and column of the taxi and of the operator's goal."""
    out = {}
    for i, key in run.key.items():
        op, p = key[:-1].split("(")
        v = view(model.states[i])
        out[i] = (*v["taxi"], *v["passengers"][p]["at" if op == "pickup" else "dest"])
    return out


def split(run: to.Run, Q: dict, seen: dict, feats: dict, tau: float, pick: random.Random | None,
          ) -> None:
    """One check: at most one split per abstract state."""
    parts = defaultdict(list)
    for i, (op, x, _acts) in run.env.items():
        parts[op, x].append(i)
    for (op, x), visits in seen.items():
        options = []
        for k in range(4):
            for v in sorted({feats[i][k] for i, _g in visits})[:-1]:
                low = [g for i, g in visits if feats[i][k] <= v]
                high = [g for i, g in visits if feats[i][k] > v]
                if min(len(low), len(high)) >= MIN_VISITS:
                    options.append((abs(mean(low) - mean(high)), k, v))
        if not options or max(options)[0] <= tau:
            continue
        _gap, k, v = pick.choice(options) if pick else max(options)
        for side in (True, False):
            for b in {b for y, b in Q[op] if y == x}:
                Q[op][(x, k, v, side), b] = Q[op][x, b]
        for i in parts[op, x]:
            run.env[i] = (op, (x, k, v, feats[i][k] <= v), run.env[i][2])


def learn(base: to.Run, feats: dict, seed: int, tau: float, *, rand: bool) -> dict:
    """taxi_overall.fewshot with the splits; its draws stay the same."""
    run = copy.copy(base)
    run.env = dict(base.env)
    rng, pick = random.Random(seed), random.Random(seed) if rand else None
    Q = {op: dict(q) for op, q in run.init.items()}
    seen: dict = defaultdict(list)
    curve, sizes, steps = [], [], 0

    def close(trace: list) -> None:
        g = 0.0
        for i, r, greedy in reversed(trace):
            g = r + tx.GAMMA * g
            if greedy:
                seen[run.env[i][:2]].append((i, g))
        trace.clear()

    for cp in to.STEPS:
        while steps < cp:
            i, trace = rng.choice(run.starts), []
            for _ in range(run.horizon):
                op, x, acts = run.env[i]
                q, q0 = Q[op], run.q0[op]
                greedy = rng.random() >= tf.EPSILON
                b, ground = to.best(q, q0, x, acts) if greedy else rng.choice(acts)
                j, r, term = rng.choice(ground)
                target = r
                if not term:
                    _op, x2, acts2 = run.env[j]
                    target += tx.GAMMA * max(q.get((x2, b2), q0) for b2, _g in acts2)
                old = q.get((x, b), q0)
                q[x, b] = old + tf.ALPHA * (target - old)
                trace.append((i, r, greedy))
                if term:
                    close(trace)
                steps += 1
                if j in run.goal or steps >= cp:
                    break
                i = j
            else:
                close(trace)
            if steps % CHECK == 0:
                split(run, Q, seen, feats, tau, pick)
                seen.clear()
        curve.append(to.success(run, Q))
        sizes.append([len({e[1] for e in run.env.values() if e[0] == op}) for op in OPS])
    return {"curve": curve, "states": sizes}


def one(job: tuple) -> None:
    s, n, taus, seeds = job
    todo = [(f"tau{t}{'_random' if r else ''}", t, r) for t in taus
            for r in ((False,) if len(taus) > 1 else (False, True))]
    todo = [t for t in todo if not (DIR / s / f"run{n}_{t[0]}.json").exists()]
    if not todo:
        return
    tc.ROUNDS = "6_least"
    model = _model(s)
    run = to.Run(OPS, f"haiku_{n}", s, model)
    feats = questions(run, model)
    if learn(run, feats, 0, float("inf"), rand=False)["curve"] != to.fewshot(run, 0):
        raise ValueError("without splits this must be taxi_overall's learner")
    (DIR / s).mkdir(parents=True, exist_ok=True)
    for name, tau, rand in todo:
        res = [learn(run, feats, seed, tau, rand=rand) for seed in seeds]
        (DIR / s / f"run{n}_{name}.json").write_text(json.dumps(res))
        print(s, n, name, round(mean(r["curve"][-1] for r in res), 3), res[0]["states"][-1],
              flush=True)


@lru_cache(1)
def _model(s: str):  # noqa: ANN202
    return nm._model(s)


def table() -> None:
    """tau 0.25 on the new maps, next to the pick without splits and Expert-written."""
    P, marks = nm.picks("taxi")["6_least"], (0, 5, 10, 25, 50)

    def load(kind: str, s: str) -> list[tuple[list, list]]:
        if kind in ("dfoci", "as is"):
            stems = [kind] if kind == "dfoci" else [f"run{n}_" + "_".join(
                f"r{P[op][n]['round']}c{P[op][n]['index']}" for op in OPS) for n in RUNS]
            return [(d["few_shot"], [0]) for d in (
                json.loads((nm.DIR / s / f"{t}.json").read_text()) for t in stems)]
        runs = [json.loads((DIR / s / f"run{n}_{kind}.json").read_text()) for n in RUNS]
        return [([r["curve"] for r in run], [sum(r["states"][k]) for r in run for k in (0, -1)])
                for run in runs]

    text = ["Whole task on the eight new maps, splits on the new map (tau 0.25). Mean over the maps"
            " of a size, five proposal runs, five seeds. States: both operators, on the map.", "",
            "| size | learner | " + " | ".join(f"{m}k" for m in marks)
            + " | states before | after |",
            "|---" * (len(marks) + 4) + "|"]
    for w, size in (("five", "5x5"), ("six", "6x6")):
        for kind in ("as is", "tau0.25", "tau0.25_random", "dfoci"):
            got = [x for s in nm.MAPS if s.startswith(w) for x in load(kind, s)]
            cells = [f"{mean(c[m] for curves, _ in got for c in curves):.2f}" for m in marks]
            n = [f"{mean(v for _c, st in got for v in st[k::2]):.0f}" for k in (0, 1)
                 ] if kind.startswith("tau") else ["", ""]
            text.append(f"| {size} | {kind} | " + " | ".join(cells + n) + " |")
        for kind in ("as is", "tau0.25"):
            per = [mean(c[-1] for s in nm.MAPS if s.startswith(w) for c in load(kind, s)[n][0])
                   for n in RUNS]
            text.append(f"| {size} | {kind}, 50k per run | "
                        + " | ".join(f"{x:.2f}" for x in per) + " | | |")
    (DIR / "table.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def main(argv: list[str]) -> int:
    if argv[0] == "table":
        table()
        return 0
    if argv[0] == "tune":
        jobs = [(s, n, TAUS, (0, 1, 2)) for s in DEV for n in RUNS]
    else:
        jobs = [(s, n, (float(argv[1]),), to.SEEDS) for s in nm.MAPS for n in RUNS]
    n = int(argv[-1]) if len(argv) > (1 if argv[0] == "tune" else 2) else 4
    with mp.get_context("spawn").Pool(n) as pool:
        for _ in pool.imap(one, jobs, chunksize=1):
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
