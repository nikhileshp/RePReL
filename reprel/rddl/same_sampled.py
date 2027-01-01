"""Taxi and Box World with sampled training data, by the rules of the grid domains
(results/studies/sampled_two/PLAN.md): act and reset only, Q-values learned from the log.

    python -m reprel.rddl.same_sampled collect DOMAIN [steps] [seed]  # data and learned Q
    python -m reprel.rddl.same_sampled count DOMAIN STEPS SEED        # only what would be kept
    export SAME_SAMPLED=1 GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1
    python -m reprel.rddl.same_sampled refine                         # Refine and Prune on the data
    python -m reprel.rddl.same_sampled show DOMAIN OP                 # the first prompt
    python -m reprel.rddl.same_sampled run [jobs]                     # at most 60 Haiku calls

``collect`` writes a second training set, ``models/<set>_sampled/model.pkl``, in the form of the
exact one, with the kept states and the learned Q-values in place of all states and the exact ones.
SAME_SAMPLED=1 makes every module of Taxi and Box World read it (``taxi_propose.SET``,
``bw_propose.SET``). The model in the file answers only for the transition of an action that was
tried: in a kept state every action was.

The rules (``grid_sampled``): epsilon 0.1, alpha 1, untried actions at 11, ties at random, an
episode ends with the task, a failed operator or the task's step limit. The Q-values are learned by
sweeps over the logged transitions. Kept: the states in which every applicable action was tried, and
from which no state within 3 steps has an untried action or no logged path to the operator's end.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import pickle
import sys
from pathlib import Path

import numpy as np

from . import bw_exact as be
from . import grid_sampled as gs
from . import prompt_ablation as pa
from . import same_planar as sl
from . import same_prompt as sp
from . import sampled_q as sq
from . import taxi_exact as tx

HOME = Path("results/studies/sampled_two")
SETS = {"taxi": (tx.OUT, "four_walls_2p"), "boxworld": (be.OUT, "train")}
VERSIONS = {"taxi": "through", "boxworld": "around"}  # Taxi is the same for both distances
MOST = 60  # calls that Nick allowed
OPS = {"taxi": ("pickup", "drop"), "boxworld": ("pick_key", "unlock")}


def folder(dom: str, sampled: bool = True) -> Path:
    root, name = SETS[dom]
    return root / "models" / (name + "_sampled" * sampled)


def load(dom: str, sampled: bool = False) -> dict:
    return pickle.loads((folder(dom, sampled) / "model.pkl").read_bytes())  # noqa: S301 - ours


def log_of(dom: str, steps: int, seed: int) -> tuple[dict, sq.Learner]:
    saved = load(dom)
    task = (sq.taxi_domain if dom == "taxi" else sq.boxworld_domain)(saved["model"])
    return saved, sq.collect(saved["model"], steps, seed, gs.EPSILON, gs.Q0, checkpoints=1,
                             domain=task, log=lambda s: None, reset_on_failure=True)[0]


def kept(learner: sq.Learner, key: str) -> list[int]:
    """The states of the operator grounding ``key`` that ``grid_sampled.trusted`` keeps."""
    names = learner.legal
    row = {s: {a: r for r, a in enumerate(names[s])} for s in names}
    seen = {(s, row[s][a]): (j if not end else gs.gd.SUCCESS if rew > 0 else gs.gd.FAILURE)
            for (s, a), (j, rew, end) in learner.data[key].items()}
    return gs.trusted(seen, lambda s: len(names[s]))


def learn(saved: dict, learner: sq.Learner) -> tuple[dict[str, tx.OperatorQ], dict]:
    """(learned Q-values of the kept states, the counts per operator)."""
    exact = {k: q for k, q in saved["q"].items() if not k.startswith("task")}
    table = sq.learned_q(learner, exact, replay=True)
    out, res = {}, {}
    for key, oq in table.items():
        keep = sorted(kept(learner, key))
        out[key] = tx.OperatorQ(key, keep, {s: oq.q[s] for s in keep})
    for op in sorted({k.split("(")[0] for k in exact}):
        keys = [k for k in exact if k.startswith(op + "(")]
        some = [(k, s) for k in keys for s in (out[k].states if k in out else ())]
        err = [abs(x - exact[k].q[s][a]) for k, s in some for a, x in out[k].q[s].items()]
        same = [out[k].optimal(s) == exact[k].optimal(s) for k, s in some]
        res[op] = {"states_all": sum(len(exact[k].states) for k in keys),
                   "states_visited": sum(len({s for s, _ in learner.data[k]}) for k in keys),
                   "states_kept": len(some),
                   "same_optimal_actions": round(float(np.mean(same)), 5) if some else None,
                   "q_error_max": round(float(max(err)), 4) if some else None}
    return out, res


def collect(dom: str, steps: int = gs.STEPS, seed: int = 0) -> None:
    saved, learner = log_of(dom, steps, seed)
    qs, res = learn(saved, learner)
    d = folder(dom)
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.pkl").write_bytes(pickle.dumps({"model": saved["model"], "q": qs}))
    res = {"domain": dom, "steps": steps, "seed": seed, "operators": res}
    (d / "sampled.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


def refine() -> None:
    """Writes the abstractions of Refine and Prune that the prompt shows."""
    from . import bw_stages, taxi_stages
    quiet = lambda s: None  # noqa: E731
    taxi_stages.run("four_walls", 2, tx.OUT / "models", quiet, "_sampled")
    bw_stages.run("train_sampled", be.OUT / "models", quiet)
    (HOME / "abstractions.json").write_text(json.dumps(
        {f"{d}/{o}": pa.refined(d, o) for d, ops in OPS.items() for o in ops}, indent=1))


# ------------------------------------------------------------------ the calls
def calls() -> int:
    return len(list((HOME / "proposals").glob("*/*/*/run*/r*/reply_*.json")))


def chain(job: tuple) -> str:
    """``same_planar.chain`` that stops at MOST calls."""
    dom, op, n = job
    version = VERSIONS[dom]
    sp.use(version)
    run = HOME / "proposals" / dom / op / version / f"run{n}"
    try:
        for r in range(1, sp.ROUNDS + 1):
            rd = run / f"r{r}"
            f = rd / f"answer_{op}.json"
            if (rd / f"scores_{op}.json").exists():
                continue
            if not f.exists():
                if calls() >= MOST:
                    raise RuntimeError(f"{MOST} calls are used")
                rd.mkdir(parents=True, exist_ok=True)
                text = sl.prompt(dom, op, version, run)
                (rd / f"prompt_{op}.txt").write_text(text)
                f.write_text(json.dumps(pa.ask(text, rd, op), indent=1))
            res = [sl.score(dom, op, c) for c in json.loads(f.read_text())["candidates"]]
            (rd / f"scores_{op}.json").write_text(json.dumps(res, indent=1, default=list))
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"{run} FAILED: {type(e).__name__}: {str(e)[:300]}"
    return f"{run} ok"


def run(jobs: int) -> None:
    todo = [(d, o, n) for n in range(5) for d, ops in OPS.items() for o in ops]
    for d, o in {(d, o) for d, o, _ in todo}:
        sl.data(d, o)  # before the fork
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(chain, todo):
            print(line, flush=True)
    print(calls(), "calls", flush=True)


def main(argv: list[str]) -> int:
    cmd, *a = argv
    if cmd == "count":
        saved, learner = log_of(a[0], int(a[1]), int(a[2]))
        print(json.dumps({"domain": a[0], "steps": int(a[1]), "seed": int(a[2]),
                          "operators": learn(saved, learner)[1]}), flush=True)
    elif cmd == "collect":
        collect(a[0], *map(int, a[1:]))
    elif not tx.SUFFIX:
        raise SystemExit("set SAME_SAMPLED=1")
    elif cmd == "run":
        run(int(a[0]) if a else 8)
    elif cmd == "show":
        print(sl.prompt(a[0], a[1], VERSIONS[a[0]], Path("/nonexistent")))
    else:
        refine()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
