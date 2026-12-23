"""Box World results as CSV files in results/boxworld/summary: curves.csv (few-shot success
from training values, means and standard errors x 1000 at steps 0, 2000, ..., 50000),
zero_shot.csv (strict zero-shot; ``random`` picks uniformly among the moves) and whole_task.csv
(curves on the whole task). Only finished runs are written.

    uv run python -m reprel.rddl.bw_export [reset]
"""

from __future__ import annotations

import json
import sys

import numpy as np

from . import bw_d2l_select as bs
from . import bw_eval as be
from . import bw_larger as bl
from .bw_zeroshot_ties import available_choice, best_available
from .zeroshot_ties import expected, within_twice

NAMES = {"ours": "Ours (deviation <= .05)", "ours_safe": "Ours (smallest safe)",
         "ours_heldout": "Ours (held-out pick)", "dfoci": "D-FOCI", "refined": "PDDL+ref", "none": "None", "pddl": "PDDL",
         "maxsat_qual": "MaxSAT", "maxsat_num": "MaxSAT values", "maxsat_chg_k9": "MaxSATk9",
         "maxsat_chg_k5": "MaxSATk5", "greedy_chg_k9": "D2Lk9g_chg", "greedy_chg_k5": "D2Lk5g_chg",
         "d2l_k9_greedy": "D2Lk9g", "d2l_k5_greedy": "D2Lk5g", "d2l_k9": "D2Lk9", "d2l_k5": "D2Lk5"}
OLD, NEW = ("new6", "eight", "three"), ("four", "five", "ten", "twelve")
DIR = be.OUT / "summary"


def line(op: str, s: str, name: str, runs: list, note: str) -> str:
    c = np.array(runs, dtype=float)
    if c.shape[1] != 51:
        raise ValueError(f"{op} {s} {name}: {c.shape[1]} checkpoints")
    means, ses = c.mean(0)[::2], (c.std(0, ddof=1) / np.sqrt(len(c)))[::2]
    f = [" ".join(str(int(round(1000 * x))) for x in v) for v in (means, ses)]
    return f"BW,{op},{s},{name},{len(c)},{f[0]},{f[1]},{note}"


def share(op: str, m: str) -> str:
    if op == "pick_key" and m in ("ours", "ours_safe"):
        return "smallest share of unsafe states (none safe)"
    if not m.startswith("maxsat"):
        return ""
    if "_chg_" in m:
        d = json.loads((bs.OUT / op / f"maxsat_{m.rsplit('_', 1)[1]}.json").read_text())
        total = d["transitions"]
    else:
        d = json.loads((be.OUT / "abstractions/d2l_maxsat_nobfs" / op / "selection.json").read_text())
        total = json.loads((bs.OUT / op / "maxsat_k9.json").read_text())["transitions"]
    n = d.get("transitions_left_out") or 0
    return f"approximate: {n} of {total} transitions left out ({n / total:.1%})" if n else "exact"


def curve(op: str, s: str, m: str) -> list | None:
    """Warm curves of a method, None when they are not finished."""
    if s in OLD and "_chg_" not in m:
        if (op, m) == ("pick_key", "none"):  # start positions counted once
            f = be.OUT / "runs/few_shot/eval_50k" / "none_one_copy.json"
            return json.loads(f.read_text())[op][s]["none"]["warm"]
        return bl.saved_curve(op, s, m)["warm"]
    f = (bs.OUT if "_chg_" in m else bl.OUT) / f"{s}.json"
    r = json.loads(f.read_text())["ops"][op].get(m) if f.exists() else None
    return r and r["success"]["warm"]


def grl(op: str, s: str) -> list:
    where = "grl" if s in OLD else "larger/grl*"
    files = sorted(be.OUT.glob(f"runs/few_shot/{where}/grl_{op}_s*.json"))
    runs = [json.loads(f.read_text())["runs"].get(s, {}) for f in files]
    return [r["transfer"]["success"] for r in runs if "transfer" in r]


def grl_task(s: str) -> list:
    """GRL without operators: one network for the whole task."""
    runs = [json.loads(f.read_text())["runs"].get(s, {})
            for f in sorted(be.OUT.glob("runs/whole_task/overall/grl_*/grl_task_s*.json"))]
    return [r["transfer"]["success"] for r in runs if "transfer" in r]


def grl_twice(op: str, s: str) -> str:
    """GRL within twice the fewest steps, from the same networks (checked: same step-0 success)."""
    files = [*be.OUT.glob(f"runs/zero_shot/zero_shot_2x/grl_{op}_s*.json"), *be.OUT.glob(f"runs/few_shot/larger/grl*/grl_{op}_s*.json")]
    runs = [json.loads(f.read_text()) for f in files]
    got = {r["seed"]: r["runs"][s]["zero_shot_2x"] for r in runs
           if "zero_shot_2x" in r["runs"].get(s, {})}
    return f"{np.mean(list(got.values())):.3f}" if len(got) == 5 else ""


def all_moves(data: be.Data, op: str) -> dict:
    acts: dict = {}
    for key, _x, i, _a, j in be.rows_of(data, op):
        acts.setdefault((key, i), []).append(j)
    return {(k, i): [((k, j), bool(data.beta[k][j]) or (k, j) not in acts, bool(data.beta[k][j]))
                     for j in js] for (k, i), js in acts.items()}


def reset_curves() -> None:
    """summary/curves_reset.csv: few-shot with episodes that start like real ones (bw_reset),
    success from those starts, every step of the plan counting equally; curves_reset_all_states.csv:
    the same runs scored from every state, as curves.csv; curves_reset_steps.csv: per plan step."""
    head = "domain,op,map,method,seeds,means,ses,note"
    out: dict[str, list[str]] = {"success": [head], "success_all_states": [head], "steps": [head]}
    for s in (*OLD, *NEW):
        saved = json.loads((be.OUT / "runs/few_shot/reset" / f"{s}.json").read_text())["ops"]
        for op in be.OPS:
            runs = {NAMES[m]: (saved[op]["methods"][m], share(op, m)) for m in NAMES}
            g = [json.loads(f.read_text())["runs"][s]["transfer"]
                 for f in sorted((be.OUT / "runs/few_shot/reset" / "grl").glob(f"grl_{op}_s*.json"))]
            runs["GRL"] = ({"success": [r["success"] for r in g],
                            "success_all_states": [r["success_all_states"] for r in g],
                            "by_grounding": {k: [r["by_grounding"][k] for r in g]
                                             for k in saved[op]["starts"]}}, "")
            for n, (r, note) in runs.items():
                for field in ("success", "success_all_states"):
                    out[field].append(line(op, s, n, r[field], note))
                for k, n_starts in saved[op]["starts"].items():
                    out["steps"].append(line(k, s, n, r["by_grounding"][k],
                                             f"{n_starts} real starts"))
    for field, name in (("success", "curves_reset"), ("steps", "curves_reset_steps"),
                        ("success_all_states", "curves_reset_all_states")):
        (DIR / f"{name}.csv").write_text("\n".join(out[field]) + "\n")


def main() -> None:
    curves = ["domain,op,map,method,seeds,means,ses,note"]
    zero = ["domain,op,map,method,zero_shot,coverage,abstract_states,unsafe,note,zero_shot_2x"]
    whole = ["domain,op,map,method,seeds,means,ses,note"]
    missing, train = [], be.load(be.TRAIN)
    for s in (*OLD, *NEW):
        test = be.load(s)
        be.TESTS = [s]
        for op in be.OPS:
            moves = all_moves(test, op)
            have = {m: c for m in NAMES if (c := curve(op, s, m)) is not None}
            missing += [f"{op}/{s}/{NAMES[m]}" for m in NAMES if m not in have]
            ms = {}
            if have:
                ms = {**(bl.methods(op, s) if "ours" in have else {}), **bs.methods(op)}
            for m, c in have.items():
                curves.append(line(op, s, NAMES[m], c, share(op, m)))
                _t, st = be.train(ms[m], train, op)
                q = be.q_init(ms[m], train, op)
                z = best_available(ms[m], q, test, op)
                twice = within_twice(available_choice(ms[m], q, test, op)[0], moves)
                zero.append(f"BW,{op},{s},{NAMES[m]},{z['success_random']:.3f},{z['coverage']:.2f},"
                            f"{st['abstract_states']},{st['unsafe']},{share(op, m)},{twice:.3f}")
            g = grl(op, s)
            if len(g) == 5:
                curves.append(line(op, s, "GRL", g, ""))
                zero.append(f"BW,{op},{s},GRL,{np.mean([c[0] for c in g]):.3f},,,,network,{grl_twice(op, s)}")
            else:
                missing.append(f"{op}/{s}/GRL ({len(g)} of 5 seeds)")
            zero.append(f"BW,{op},{s},random,{expected(moves, list(moves), be.MAX_STEPS):.3f},,,,"
                        f"uniform over moves,{within_twice(moves, moves):.3f}")
            print(op, s, len(have), "methods", flush=True)
        f = be.OUT / "runs/whole_task/overall" / f"{s}.json"
        if f.exists():
            for n, r in json.loads(f.read_text())["methods"].items():
                m, how = n.split(" / ")
                label = NAMES.get(m, "MaxSAT")  # maxsat_chg_k12: the whole task's k = 12
                whole.append(line("task", s, f"{label} ({'with' if how == 'operators' else 'no'}"
                                  " operators)", r["success"]["warm"],
                                  f"strict zero-shot {r['zero_shot']['success_random']:.3f}"
                                  + (f"; {share('task', m)}" if how != "operators" else "")
                                  .removesuffix("; ")))
            g = grl_task(s)
            if len(g) == 5:
                whole.append(line("task", s, "GRL (no operators)", g,
                                  f"strict zero-shot {np.mean([c[0] for c in g]):.3f}; "
                                  "network trained for 200000 steps"))
            else:
                missing.append(f"whole task/{s}/GRL ({len(g)} of 5 seeds)")
        else:
            missing.append(f"whole task/{s}")
    DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("curves", curves), ("zero_shot", zero), ("whole_task", whole)):
        (DIR / f"{name}.csv").write_text("\n".join(rows) + "\n")
    (DIR / "missing.txt").write_text("\n".join(missing) + "\n")
    print("missing:", missing)


if __name__ == "__main__":
    reset_curves() if sys.argv[1:] == ["reset"] else main()
