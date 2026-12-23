"""Every tabular Box World method on further held-out sets (more boxes: ``four`` 8x8, ``five`` 9x9;
larger maps with 2 boxes: ``ten``, ``twelve``), with the protocol of the earlier sets unchanged:
strict zero-shot (bw_zeroshot_ties.best_available) and few-shot (bw_eval.fewshot, warm and cold,
5 seeds, 50,000 steps). Training maps and all selections are those of the earlier runs.

``--check`` runs an earlier set and compares every curve with the saved ones.

    uv run python -m reprel.rddl.bw_larger --set four --jobs 3   # -> larger/four.json
    uv run python -m reprel.rddl.bw_larger --set three --check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import bw_cells as bc
from . import bw_eval as be
from . import bw_fewshot_picks as fp
from .bw_d2l import GHN_BW, GRLInputs, feature_names
from .bw_d2l_table import FEATURES, BWUnsafe, method
from .bw_eval_ours import candidates, ours, select
from .bw_zeroshot_ties import best_available
from .d2l_greedy import greedy

OUT = be.OUT / "runs/few_shot/larger"
BUILTIN = ("dfoci", "refined", "none", "pddl")
# the proposer's candidate (round, index) under two other selection rules: no unsafe state and
# fewest states (pick_key: none is safe, the smallest unsafe share); highest success on a
# left-out training map and fewest states
PICKS = {"ours_safe": {"pick_key": (10, 3), "unlock": (3, 0)},
         "ours_heldout": {"pick_key": (10, 0), "unlock": (1, 1)}}


def greedy_columns(op: str, k: int, names: list[str], train: GRLInputs) -> list[int]:
    """The saved greedy selection (bw_d2l_table) of an operator; for the whole task, selected here
    the same way on the training maps and saved."""
    f = (be.OUT / "runs/whole_task/overall" / f"d2l_k{k}_task_features_greedy.txt" if op == "task" else
         be.OUT / f"abstractions/d2l_k{k}_nobfs" / f"{op}_features_greedy.txt")
    if not f.exists():
        data = be.load(be.TRAIN)
        cols = greedy(BWUnsafe(be.rows_of(data, op), data, train), list(range(len(names))))
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("".join(names[c] + "\n" for c in cols))
    return [names.index(x) for x in f.read_text().split()]


def d2l(op: str, k: int, s: str) -> dict[str, be.Method]:
    """The tabular D2L rows: the greedy selection (main) and all features."""
    root = Path(GHN_BW).with_name(f"bw_k{k}")
    feats = root / op / FEATURES
    dirs = {be.TRAIN: root / op, s: root / f"test_{s}" / op}
    for d in dirs.values():
        if Path((d / "grl_features.txt").read_text().strip()) != feats:
            raise ValueError(f"{d} was not evaluated with the training features")
    names = feature_names(feats)
    inputs = {x: GRLInputs(d, len(names)) for x, d in dirs.items()}
    return {f"d2l_k{k}_greedy": method(op, inputs, greedy_columns(op, k, names, inputs[be.TRAIN])),
            f"d2l_k{k}": method(op, inputs, list(range(len(names))))}


def picks(op: str) -> dict[str, be.Method]:
    c = {(h["round"], h["index"]): h for h in candidates(op)}
    return {n: ours(op, c[k[op]]) for n, k in PICKS.items()}


def methods(op: str, s: str) -> dict[str, be.Method]:
    val = bc.values(op)
    return {"ours": ours(op, select(op)), **picks(op), **{n: be.builtin(n, op) for n in BUILTIN},
            "maxsat_qual": bc.maxsat_method(op, "qual", val),
            "maxsat_num": bc.maxsat_method(op, "num", val),
            **d2l(op, 5, s), **d2l(op, 9, s)}


def saved_curve(op: str, s: str, n: str) -> dict:
    """{warm, cold} of an earlier set."""
    f, prefix = {"ours": ("runs/few_shot", "Ours"),
                 "ours_safe": ("runs/few_shot", {"pick_key": "Ours", "unlock": "r3c0"}[op]),
                 "ours_heldout": ("runs/few_shot", {"pick_key": "r10c0", "unlock": "r1c1"}[op]), "maxsat_qual": (f"abstractions/d2l_maxsat_nobfs/{op}", "D2L Max-SAT, zero"),
                 "maxsat_num": (f"abstractions/d2l_maxsat_nobfs/{op}", "D2L Max-SAT, values"),
                 "d2l_k5": ("abstractions/d2l_k5_nobfs", "D2L k=5 all"),
                 "d2l_k5_greedy": ("abstractions/d2l_k5_nobfs", "D2L k=5 greedy"),
                 "d2l_k9_greedy": ("abstractions/d2l_k9_nobfs", "D2L k=9 greedy"),
                 "d2l_k9": ("abstractions/d2l_k9_nobfs", "D2L k=9 all")}.get(n, ("runs/few_shot/eval_50k", n))
    c = json.loads((be.OUT / f / "fewshot_picks.json").read_text())["curves"][op][s]
    return next(v for k, v in c.items() if k.startswith(prefix))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--picks", action="store_true", help="only add PICKS to a finished set")
    a = ap.parse_args(argv)
    be.TESTS = [a.set]
    data = {n: be.load(n) for n in (be.TRAIN, a.set)}
    res: dict = {"set": a.set, "checkpoints": fp.STEPS, "seeds": list(fp.SEEDS), "ops": {}}
    for op in be.OPS:
        for n, m in (picks(op) if a.picks else methods(op, a.set)).items():
            _t, st = be.train(m, data[be.TRAIN], op)
            q = bc.add(op, n, m, data)
            z = best_available(m, q, data[a.set], op)
            res["ops"].setdefault(op, {})[n] = {**st, "zero_shot": z}
            print(op, a.set, n, st, "zero-shot", round(z["success_random"], 3), "coverage",
                  round(z["coverage"], 3), flush=True)
    fp.RUNS = {k: v for k, v in fp.RUNS.items() if k[1] == a.set}
    curves = bc.curves(bc.learn(a.jobs))
    for op in be.OPS:
        for n, c in curves[op][a.set].items():
            res["ops"][op][n]["success"] = c
            if a.check:
                old = saved_curve(op, a.set, n)
                same = all(np.allclose(c[m], old[m]) for m in c)
                print("check", op, a.set, n, "identical" if same else "DIFFERENT", flush=True)
    if not a.check:
        OUT.mkdir(parents=True, exist_ok=True)
        f = OUT / f"{a.set}.json"
        if a.picks:
            old = json.loads(f.read_text())
            for op, got in res["ops"].items():
                old["ops"][op].update(got)
            res = old
        f.write_text(json.dumps(res))
    print("DONE", a.set, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
