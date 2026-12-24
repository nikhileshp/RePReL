"""One Taxi cell (operator x method x held-out set) at a time: strict zero-shot (zeroshot_ties)
and few-shot curves (taxi_fewshot.run unchanged, warm and cold, 5 seeds, 50,000 steps), for every
tabular method. Abstract states are replaced by integer ids before learning, which changes no
result (ties break by abstract action). ``merge`` checks seeds 0-2 against the earlier 3-seed
curves and writes the tables.

    uv run python -m reprel.rddl.taxi_cells run --op drop --method d2l_k9_all --set six_open_2p
    uv run python -m reprel.rddl.taxi_cells merge    # -> results/taxi/runs/few_shot/cells/{table.md,...}
"""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext

import numpy as np

from . import taxi_d2l as td
from . import taxi_d2l_maxsat as mx
from . import taxi_fewshot as tf
from . import taxi_propose as tp
from .taxi_grl import GROUND_TASK
from .taxi_exact import OUT
from .proposal_picks import ROUNDS, picks
from .taxi_generalize import candidates, test_rows
from .taxi_zeroshot_ties import SETS, SIX, evaluate

DIR = OUT / "runs/few_shot/cells"
RESET = OUT / "runs/few_shot/cells_reset"
ALL_SETS = SETS + SIX
SEEDS = (0, 1, 2, 3, 4)
TABLES = {"none": "No abstraction", "dfoci": "D-FOCI", "pddl": "PDDL init DBN no refinement",
          "refined": "PDDL init DBN + refinement"}
# the proposer's candidate (round, index) under two other selection rules: no unsafe state and
# fewest states; highest success on a left-out training map (taxi_heldout) and fewest states
PICKS = {"ours_safe": {"pickup": (2, 0), "drop": (4, 2)},
         "ours_heldout": {"pickup": (1, 2), "drop": (3, 0)}}
METHODS = {**TABLES, "ours": "Ours", "ours_pruned": "Ours, pruned",
           "ours_safe": "Ours (smallest safe)", "ours_heldout": "Ours (held-out pick)",
           **{f"d2l_k{k}_{r}": f"D2L k={k}, {r}" for k in (5, 9) for r in ("all", "greedy")},
           "maxsat_qual": "D2L Max-SAT, zero / non-zero", "maxsat_num": "D2L Max-SAT, values",
           **{f"{rule}_chg_k{k}": f"D2L k={k}, {label}, zero / non-zero + change"
              for rule, label in (("greedy", "greedy"), ("maxsat", "Max-SAT")) for k in (9, 5)}}


def table_candidate(op: str, method: str) -> dict:
    if method == "ours_pruned":
        return next(iter(json.loads((OUT / "runs/few_shot/fewshot_extra.json").read_text())[op].values()))
    if op == "task":  # the ground state and the ground action
        return GROUND_TASK
    if method.startswith("haiku_"):
        return picks("taxi")[ROUNDS][op][int(method[6:])]["cand"]
    if method in PICKS:
        r, k = PICKS[method][op]
        f = OUT / "proposals/main" / op / f"r{r}" / f"answer_{op}.json"
        return json.loads(f.read_text())["candidates"][k]
    name = TABLES.get(method, "Haiku selected")
    return next(c for n, c in candidates(op).items() if n.startswith(name))


def d2l_lookup(op: str, k: int, rep: str, s: str, rows, data, trows, tdata):  # noqa: ANN001, ANN201
    """phi / psi of taxi_zeroshot_ties.d2l for one test set."""
    td.NO_BFS["on"] = True
    root = td.GHN_TAXI / f"rddl4x4_k{k}"
    d, t = root / op, root / f"test_{s}" / op
    if (t / "grl_features.txt").read_text().strip() != (d / "features.io").as_posix():
        raise ValueError(f"{t} was not evaluated with the training features.io")
    names, _comp, mat = td.read_matrix(d)
    gcols = td.grl_features(d, names)
    pos = td.kept_positions(names, gcols)
    if rep == "greedy":
        sc = json.loads((OUT / f"abstractions/d2l_k{k}_nobfs" / op / "scores.json").read_text())
        fnames = [names[c] for c in gcols]
        pos = [fnames.index(n) for n in sc["greedy_subsets"]["dir"]]
    look = td.Lookup()
    n = len(pos)
    for dd, vals, r_, d_ in ((d, mat[:, gcols], rows, data),
                             (t, np.load(t / "grl_values.npy"), trows, tdata)):
        look.add(td.state_table(dd, vals[:, pos]), d_, None)
    return look.cand(list(range(n)), "dir")


def candidate(op: str, method: str, s: str, rows, data, trows, tdata):  # noqa: ANN001, ANN201
    """phi / psi of a method and, for the D2L rows, the lookup functions behind them."""
    fns: dict = {}
    if method.startswith("d2l"):
        _, k, rep = method.split("_")
        cand, fns = d2l_lookup(op, int(k[1:]), rep, s, rows, data, trows, tdata)
    elif method.startswith("maxsat") or method.startswith("greedy"):
        rule, _, k = method.split("_") if "_chg_" in method else (None, None, None)
        mx.OPTS["sel"] = f"sel_{rule}_{k}" if rule else "sel_opt"
        look = mx.SelLookup()
        for d, r_, d_ in ((mx.ROOT / op, rows, data), (mx.ROOT / f"test_{s}" / op, trows, tdata)):
            look.add(r_, d_, td.state_table(d, mx.load_values(d, "chg")))
        cand, fns = look.cand("qual" if rule else method.split("_")[1], "chg")
    else:
        cand = table_candidate(op, method)
    return cand, fns


def patched(fns: dict):  # noqa: ANN201
    """Route the D2L rows' phi / psi to their lookups; the other rows are ordinary code."""
    return td._patched(fns) if fns else nullcontext()


def build(op: str, method: str, s: str) -> tuple[tf.TestMDP, dict]:
    rows, data = tp.load_rows(op)
    trows, tdata = test_rows(op, s)
    cand, fns = candidate(op, method, s, rows, data, trows, tdata)
    with patched(fns):
        init, mdp = tf.train_values(cand, rows, data), tf.TestMDP(cand, trows, tdata)
    ids: dict = {}
    init = {(ids.setdefault(x, len(ids)), b): v for (x, b), v in init.items()}
    mdp.x = {k: ids.setdefault(x, len(ids)) for k, x in mdp.x.items()}
    mdp.names = {n: x for x, n in ids.items()}  # the abstract state of an id
    mdp.acts = {k: dict(v) for k, v in mdp.acts.items()}
    return mdp, init


def run(op: str, method: str, s: str) -> None:
    mdp, init = build(op, method, s)
    res = {"op": op, "method": method, "set": s, "seeds": list(SEEDS),
           "checkpoints": list(tf.CHECKPOINTS), "train_abstract_states": len({x for x, _ in init}),
           "zero_shot": evaluate(mdp, init), "success": {}}
    mdp.default = float(np.mean(list(init.values())))
    for mode in ("warm", "cold"):
        res["success"][mode] = []
        for seed in SEEDS:
            succ: list[float] = []
            tf.run({}, init if mode == "warm" else {}, mdp, seed, succ)
            res["success"][mode].append(succ)
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / f"{op}__{method}__{s}.json").write_text(json.dumps(res))
    print(op, method, s, "zero-shot", round(res["zero_shot"]["success_random"], 3), "warm end",
          round(float(np.mean([c[-1] for c in res["success"]["warm"]])), 3), flush=True)


def run_reset(op: str, method: str, s: str) -> None:
    """The warm few-shot run with episodes that start like real ones (taxi_fewshot.episode_starts);
    success from those starts and, as in ``run``, from every state of the operator."""
    mdp, init = build(op, method, s)
    trows, tdata = test_rows(op, s)
    mdp.starts = tf.episode_starts(op, trows, tdata["model"])
    mdp.default = float(np.mean(list(init.values())))
    res: dict = {"op": op, "method": method, "set": s, "seeds": list(SEEDS),
                 "checkpoints": list(tf.CHECKPOINTS), "starts": len(mdp.starts),
                 "states": len(mdp.states), "success": [], "success_all_states": []}
    for seed in SEEDS:
        succ: list[float] = []
        every: list[float] = []
        tf.run({}, init, mdp, seed, succ, every)
        res["success"].append(succ)
        res["success_all_states"].append(every)
    RESET.mkdir(parents=True, exist_ok=True)
    (RESET / f"{op}__{method}__{s}.json").write_text(json.dumps(res))
    print(op, method, s, len(mdp.starts), "starts of", len(mdp.states), "states; end",
          round(float(np.mean([c[-1] for c in res["success"]])), 3), "all states",
          round(float(np.mean([c[-1] for c in res["success_all_states"]])), 3), flush=True)


def earlier(op: str, method: str, s: str) -> dict | None:
    """The 3-seed curves of Dec 21, if any."""
    if method in PICKS:
        return None
    if method in TABLES or method.startswith("ours"):
        f, key = OUT / "runs/few_shot/fewshot_steps" / f"fewshot_{op}.json", TABLES.get(method, "Haiku selected")
        key = "Haiku drop pruned" if method == "ours_pruned" else key
    elif method.startswith("d2l"):
        _, k, rep = method.split("_")
        f, key = OUT / f"abstractions/d2l_{k}_nobfs" / op / "fewshot_steps.json", f"D2L {'all_d2l' if rep == 'all' else rep}"
    else:
        return None
    runs = json.loads(f.read_text())["runs"].get(s, {})
    r = next((v for n, v in runs.items() if n.startswith(key)), None)
    return r and {"warm": r["transfer"]["success_per_seed"], "cold": r["scratch"]["success_per_seed"]}


def merge() -> None:
    marks = (0, 2_000, 10_000, 50_000)
    lines = ["# Taxi: every tabular method on every held-out map", "",
             "Strict zero-shot: best available abstract action by mean training Q*, random among "
             "grouped moves (5 seeds), unseen abstract state fails. Few-shot: start from training "
             "values, mean success of 5 seeds; no BFS features in any method.", "",
             "| op | map | method | zero-shot | coverage | "
             + " | ".join(f"{m // 1000}k" for m in marks) + " | 50k from scratch |",
             "|---" * (6 + len(marks)) + "|"]
    bad, missing = [], []
    for op in ("pickup", "drop"):
        for s in ALL_SETS:
            for m, label in METHODS.items():
                if m == "ours_pruned" and op == "pickup":
                    continue
                f = DIR / f"{op}__{m}__{s}.json"
                if not f.exists():
                    missing.append(f.stem)
                    continue
                r = json.loads(f.read_text())
                old = earlier(op, m, s)
                if old and any(not np.allclose(old[k], r["success"][k][:3]) for k in old):
                    bad.append(f.stem)
                w = np.mean(r["success"]["warm"], 0)
                c = np.mean(r["success"]["cold"], 0)
                z = r["zero_shot"]
                lines.append(f"| {op} | {s} | {label} | {z['success_random']:.3f} | "
                             f"{z['coverage']:.2f} | " + " | ".join(
                                 f"{w[r['checkpoints'].index(k)]:.3f}" for k in marks)
                             + f" | {c[-1]:.3f} |")
    print("differs from the 3-seed runs:", bad or "none", "| missing:", missing or "none")
    (DIR / "table.md").write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["run", "merge", "reset"])
    ap.add_argument("--op", choices=["pickup", "drop"])
    ap.add_argument("--method", choices=list(METHODS))
    ap.add_argument("--set", choices=list(ALL_SETS))
    a = ap.parse_args(argv)
    if a.cmd == "merge":
        merge()
    else:
        (run if a.cmd == "run" else run_reset)(a.op, a.method, a.set)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
