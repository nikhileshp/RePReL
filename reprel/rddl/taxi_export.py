"""Taxi results as two CSV files, results/taxi/summary/{curves,zero_shot}.csv.

curves: few-shot success from training values; means and standard errors x 1000 at steps
0, 2000, ..., 50000 (26 values each). zero_shot: strict zero-shot success, coverage, training
abstract states and unsafe ones; ``random`` picks uniformly among the ground actions.

    uv run python -m reprel.rddl.taxi_export [whole-task | reset]
"""

from __future__ import annotations

import json
import sys

import numpy as np

from . import taxi_cells as tc
from . import taxi_fewshot as tf
from . import taxi_propose as tp
from .taxi_exact import OUT
from .taxi_generalize import test_rows
from .taxi_zeroshot_ties import choices
from .zeroshot_ties import expected, within_twice

NAMES = {"ours": "Ours (deviation <= .05)", "ours_safe": "Ours (smallest safe)",
         "ours_heldout": "Ours (held-out pick)", "ours_pruned": "Ours pruned", "dfoci": "D-FOCI", "refined": "PDDL+ref",
         "none": "None", "pddl": "PDDL", "maxsat_qual": "MaxSAT", "maxsat_num": "MaxSAT values",
         "maxsat_chg_k9": "MaxSATk9", "maxsat_chg_k5": "MaxSATk5", "greedy_chg_k9": "D2Lk9g_chg",
         "greedy_chg_k5": "D2Lk5g_chg", "d2l_k9_greedy": "D2Lk9g", "d2l_k5_greedy": "D2Lk5g",
         "d2l_k9_all": "D2Lk9", "d2l_k5_all": "D2Lk5"}
DIR = OUT / "summary"


def line(op: str, s: str, name: str, runs: list, note: str, domain: str = "Taxi") -> str:
    c = np.array(runs, dtype=float)
    if c.shape[1] != 51:
        raise ValueError(f"{op} {s} {name}: {c.shape[1]} checkpoints")
    means, ses = c.mean(0)[::2], (c.std(0, ddof=1) / np.sqrt(len(c)))[::2]
    f = [" ".join(str(int(round(1000 * x))) for x in v) for v in (means, ses)]
    return f"{domain},{op},{s},{name},{len(c)},{f[0]},{f[1]},{note}"


def share(op: str, m: str) -> str:
    """How much of the training sample a Max-SAT selection had to leave out."""
    if m.startswith("maxsat_chg"):
        d = json.loads((OUT / "abstractions/d2l_chg" / op / f"maxsat_{m[-2:]}.json").read_text())
    elif m.startswith("maxsat"):
        d = json.loads((OUT / "abstractions/d2l_maxsat_nobfs" / op / "selection.json").read_text())
        d = d["variants"]["chg"]
    else:
        return ""
    n = d.get("transitions_left_out") or 0
    t = d["transitions"]
    return f"approximate: {n} of {t} transitions left out ({n / t:.1%})" if n else "exact"


def reset_curves() -> None:
    """summary/curves_reset.csv: few-shot with episodes that start like real ones, success from those
    starts; curves_reset_all_states.csv: the same runs scored from every state, as curves.csv."""
    for field, name in (("success", "curves_reset"), ("success_all_states", "curves_reset_all_states")):
        out = ["domain,op,map,method,seeds,means,ses,note"]
        for op in ("pickup", "drop"):
            for s in tc.ALL_SETS:
                for m in NAMES:
                    if m == "ours_pruned" and op == "pickup":
                        continue
                    r = json.loads((tc.RESET / f"{op}__{m}__{s}.json").read_text())
                    out.append(line(op, s, NAMES[m], r[field], share(op, m)))
                g = [json.loads(f.read_text())["runs"][s]["transfer"][field]
                     for f in sorted((OUT / "runs/few_shot/grl_reset").glob(f"grl_{op}_s*.json"))]
                out.append(line(op, s, "GRL", g, ""))
        (DIR / f"{name}.csv").write_text("\n".join(out) + "\n")


def whole_task() -> None:
    """summary/whole_task.csv: the runs of taxi_overall and GRL without operators."""
    out = ["domain,op,map,method,seeds,means,ses,note"]
    for s in tc.ALL_SETS:
        for part in ("with", "without"):
            r = json.loads((OUT / "runs/whole_task/overall" / f"{s}_{part}.json").read_text())
            for n, m in r["methods"].items():
                k, how = n.split(" / ")
                note = f"strict zero-shot {m['zero_shot']['success_random']:.3f}"
                if part == "without" and k.startswith("maxsat"):
                    d = json.loads((OUT / "abstractions/d2l_chg" / "task" / f"{k.replace('_chg', '')}.json")
                                   .read_text())
                    n_out, t = d.get("transitions_left_out") or 0, d["transitions"]
                    note += (f"; approximate: {n_out} of {t} transitions left out ({n_out / t:.1%})"
                             if n_out else "; exact")
                label = NAMES.get(k, "MaxSAT")  # maxsat_chg_k12: the whole task's k = 12
                out.append(line("task", s, f"{label} ({'with' if how == 'operators' else 'no'}"
                                " operators)", m["success"], note))
        g = [json.loads(f.read_text())["runs"][s]["transfer"]["success"] for f in sorted(
            (OUT / "runs/whole_task/overall" / ("grl_3p" if s == "four_open_3p" else "grl_2p")).glob("*.json"))]
        out.append(line("task", s, "GRL (no operators)", g,
                        f"strict zero-shot {np.mean([c[0] for c in g]):.3f}; "
                        "network trained for 200000 steps"))
    (DIR / "whole_task.csv").write_text("\n".join(out) + "\n")


def main() -> None:
    curves = ["domain,op,map,method,seeds,means,ses,note"]
    zero = ["domain,op,map,method,zero_shot,coverage,abstract_states,unsafe,note,zero_shot_2x"]
    for op in ("pickup", "drop"):
        rows, data = tp.load_rows(op)
        size = {}
        for m in NAMES:
            if m == "ours_pruned" and op == "pickup":
                continue
            cand, fns = tc.candidate(op, m, "five_2p", rows, data, *test_rows(op, "five_2p"))
            with tc.patched(fns):
                r = tp.score(op, cand, rows, data)
            size[m] = (r["abstract_states"], r["unsafe"])
            print(op, m, size[m], flush=True)
        for s in tc.ALL_SETS:
            mdp = tf.TestMDP(tc.table_candidate(op, "none"), *test_rows(op, s))
            moves = {x: [(s2, t or s2 not in mdp.x, bool(t and r > 0)) for b in mdp.acts[x]
                         for _a, s2, r, t in mdp.acts[x][b]] for x in mdp.states}
            for m, (n, u) in size.items():
                r = json.loads((tc.DIR / f"{op}__{m}__{s}.json").read_text())
                curves.append(line(op, s, NAMES[m], r["success"]["warm"], share(op, m)))
                z = r["zero_shot"]
                zero.append(f"Taxi,{op},{s},{NAMES[m]},{z['success_random']:.3f},{z['coverage']:.2f},"
                            f"{n},{u},{share(op, m)},"
                            f"{within_twice(choices(*tc.build(op, m, s))[0], moves):.3f}")
            g = [json.loads(f.read_text())["runs"][s]["transfer"]["success"] for f in
                 sorted((OUT / "runs/few_shot/grl_nobfs_all").glob(f"grl_{op}_s*.json"))]
            curves.append(line(op, s, "GRL", g, ""))
            z2 = [json.loads(f.read_text())["runs"].get(s, {}).get("zero_shot_2x") for f in
                  sorted((OUT / "runs/zero_shot/zero_shot_2x").glob(f"grl_{op}_s*.json"))]
            twice = f"{np.mean(z2):.3f}" if len(z2) == 5 and None not in z2 else ""
            zero.append(f"Taxi,{op},{s},GRL,{np.mean([c[0] for c in g]):.3f},,,,network,{twice}")
            zero.append(f"Taxi,{op},{s},random,{expected(moves, mdp.states, tf.MAX_STEPS):.3f},,,,"
                        f"uniform over ground actions,{within_twice(moves, moves):.3f}")
            print(zero[-1], flush=True)
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / "curves.csv").write_text("\n".join(curves) + "\n")
    (DIR / "zero_shot.csv").write_text("\n".join(zero) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["whole-task"]:
        whole_task()
    elif sys.argv[1:] == ["reset"]:
        reset_curves()
    else:
        main()
