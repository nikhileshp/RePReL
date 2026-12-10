"""Ours against the replay-control baselines (plan R8), from stored records only.

Part 1, per setting: steps to the first evaluation with success >= 0.9 and the area under the
success curve, median [min-max] over seeds, for Ours (1d, Table 2 protocol,
``exp1/warm_c``) and each baseline of ``exp1/replay_control`` (full state, D-FOCI, LLM
only). Ours' curve chains every round and the final training (domain schedule), as
``scripts/dynabs_paper_curves.py``. Area = mean success over the setting's matched budget
B (300K Taxi 1-2p and Office, 400K Taxi 3p, 500K Box World): success is a step function
(each evaluation's value held until the next, 0 before the first); a curve that ends before
B keeps its last value, one that runs past B is cut at B. Steps to 0.9 are not cut.

Part 2, Box World: Ours' final abstraction against D-FOCI's (``reprel/dfoci/
boxworld_table1.yaml``), per operator, on the same rows: the stored rows of Ours' final
training (``warm_c/raw/1d_boxworld_<seed>/final_<op>``), all rows. Each abstraction is a set
of variables; phi(s) = their values. D-FOCI's relevant literals for pick_key(K) /
unlock(L) are the closure of its statements: neighbor(Dir,C) for every C (the columns
neighbor(Dir,Sensed) and the columns of keys and locks (pick_key: neighbor(Dir,K),
neighbor(Dir,Lock); unlock: neighbor(Dir,Key), neighbor(Dir,L)), and the out-of-scope part's
neighbor(Dir,Q) atoms), agent-at(L1), direction(<arg>,Dir2) and
own(K) / open(L). Ours: the final DBN's kept variables. Per abstraction: distinct (phi(s),
action) groups, rows per group, and groups whose rows disagree on the reward, on the ending,
or on phi(s') (the next state's values of the same variables; for the out-of-scope part
read from the next row of the same trajectory, rows without one are left out of the phi(s')
test).

Usage:
    PYTHONPATH=scripts uv run python scripts/dynabs_replay_compare.py

Writes ``results/dynabs/exp1/replay_control/compare/{curves.csv,curves.md,boxworld.csv,
boxworld.md}``.
"""

from __future__ import annotations

import collections
import csv
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_exp1_coverage import _table
from dynabs_matched_budget import BUDGETS
from dynabs_paper_curves import chained

EXP1 = Path("results/dynabs/exp1")
OUT = EXP1 / "replay_control/compare"
SETTINGS = ("taxi_p1", "taxi_p2", "taxi_p3", "office", "boxworld")
NAMES = {"1d": "Ours (1d)", "none": "Full state", "dfoci": "D-FOCI", "llm": "LLM only"}
SEEDS = range(3000, 3010)
DFOCI = {"pick_key": ("neighbor(Dir,Sensed)", "neighbor(Dir,K)", "neighbor(Dir,Lock)",
                      "agent-at(Sensed)", "direction(K,Dir)", "own(K)"),
         "unlock": ("neighbor(Dir,Sensed)", "neighbor(Dir,Key)", "neighbor(Dir,L)",
                    "agent-at(Sensed)", "direction(L,Dir)", "open(L)")}  # fmt: skip


def curve_of(kind: str, setting: str, seed: int) -> list[tuple[float, float]]:
    """(steps, success) of one run."""
    if kind == "1d":
        record = json.loads((EXP1 / f"warm_c/runs/1d_{setting}_{seed}.json").read_text())
        return chained(record, "steps")
    record = json.loads((EXP1 / f"replay_control/{kind}_{setting}_{seed}.json").read_text())
    return [(e["steps"], e["success"]) for e in record["evaluations"]]


def first_reach(curve: list[tuple[float, float]], level: float = 0.9) -> float | None:
    return next((x for x, y in curve if y >= level - 1e-9), None)


def area(curve: list[tuple[float, float]], budget: float) -> float:
    """Mean success over [0, budget], success held from each evaluation to the next."""
    total, x0, y0 = 0.0, 0.0, 0.0
    for x, y in curve:
        if x >= budget:
            break
        total += (x - x0) * y0
        x0, y0 = x, y
    return (total + (budget - x0) * y0) / budget


def fmt(vals: list[float], digits: int = 2, scale: float = 1.0) -> str:
    vals = [v / scale for v in vals]
    return f"{statistics.median(vals):.{digits}f} [{min(vals):.{digits}f}–{max(vals):.{digits}f}]"


def part1() -> list[str]:
    rows, lines = [], []
    lines += ["## Part 1. Steps to success ≥ 0.9 and area under the success curve", "",
              "Median [min–max] over seeds 3000-3009. Steps in thousands of environment steps; "
              "runs that never reach 0.9 are counted and left out of the steps column. Area = "
              "mean success over the matched budget B.", "",
              "| setting | B | method | final success | reached 0.9 | steps to 0.9 (K) | "
              "area |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for setting in SETTINGS:
        budget = BUDGETS[setting]
        for kind in ("1d", "none", "dfoci", "llm"):
            curves = [curve_of(kind, setting, s) for s in SEEDS]
            reach = [first_reach(c) for c in curves]
            areas = [area(c, budget) for c in curves]
            final = [c[-1][1] for c in curves]
            got = [r for r in reach if r is not None]
            for s, c, r, a in zip(SEEDS, curves, reach, areas, strict=True):
                rows.append({"setting": setting, "method": kind, "seed": s, "budget": budget,
                             "final_success": c[-1][1], "last_step": c[-1][0],
                             "steps_to_0.9": r, "area": round(a, 4)})  # fmt: skip
            lines.append(f"| {setting} | {budget // 1000}K | {NAMES[kind]} | {fmt(final)} | "
                         f"{len(got)}/10 | {fmt(got, 0, 1000) if got else '—'} | "
                         f"{fmt(areas)} |")  # fmt: skip
    with (OUT / "curves.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return lines


def hidden_neighbors(part: Any) -> tuple[str, ...]:
    """The other keys' neighbor(Dir,Q) atoms of an out-of-scope value."""
    atoms = [a for obj in part for a in (obj if isinstance(obj, tuple) else (obj,))]
    return tuple(sorted(a for a in atoms if isinstance(a, str) and a.startswith("neighbor(")))


def test(keys: list[Any], nexts: list[Any], actions: np.ndarray, rewards: np.ndarray,
         dones: np.ndarray) -> dict[str, Any]:  # fmt: skip
    """Groups, rows per group and groups with a disagreement on each target."""
    seen: dict[tuple, dict[str, set]] = collections.defaultdict(
        lambda: {"r": set(), "d": set(), "n": set(), "rows": [0]})
    for k, n, a, r, d in zip(keys, nexts, actions, rewards, dones, strict=True):
        g = seen[(k, int(a))]
        g["rows"][0] += 1
        g["r"].add(int(r))
        g["d"].add(int(d))
        if n is not None and not d:
            g["n"].add(n)
    groups = len(seen)
    reward = sum(len(g["r"]) > 1 for g in seen.values())
    ending = sum(len(g["d"]) > 1 for g in seen.values())
    nxt = sum(len(g["n"]) > 1 for g in seen.values())
    rows_bad = sum(g["rows"][0] for g in seen.values()
                   if len(g["r"]) > 1 or len(g["d"]) > 1 or len(g["n"]) > 1)  # fmt: skip
    return {"states": len({k for k, _ in seen}), "groups": groups,
            "rows_per_group": len(keys) / groups, "reward": reward, "ending": ending,
            "next": nxt, "any": sum(len(g["r"]) > 1 or len(g["d"]) > 1 or len(g["n"]) > 1
                                    for g in seen.values()),
            "rows_in_conflict": rows_bad / len(keys)}  # fmt: skip


def part2() -> list[str]:
    rows = []
    for seed in SEEDS:
        record = json.loads((EXP1 / f"warm_c/runs/1d_boxworld_{seed}.json").read_text())
        for op in ("pick_key", "unlock"):
            table, arrays = _table(EXP1 / f"warm_c/raw/1d_boxworld_{seed}/final_{op}")
            cols = list(table.columns)
            by_code = {code: vals for vals, code in table.values.items()}
            hid = {code: vals for vals, code in table.hidden_values.items()}
            now, nxt = arrays["now"], arrays["next"]
            traj, step, hidden = arrays["trajectory"], arrays["step"], arrays["hidden"]
            after = {(int(t), int(s)): int(h) for t, s, h in zip(traj, step, hidden, strict=True)}
            ours = tuple(record["final"][op]["kept"])
            for name, kept, extra in (("Ours", ours, False), ("D-FOCI", DFOCI[op], True)):
                idx = [cols.index(c) for c in kept]
                keys, nexts = [], []
                for i in range(len(now)):
                    k = tuple(by_code[int(now[i])][j] for j in idx)
                    n = tuple(by_code[int(nxt[i])][j] for j in idx)
                    if extra:
                        k += hidden_neighbors(hid[int(hidden[i])])
                        h2 = after.get((int(traj[i]), int(step[i]) + 1))
                        n = None if h2 is None else n + hidden_neighbors(hid[h2])
                    keys.append(k)
                    nexts.append(n)
                found = test(keys, nexts, arrays["action"], arrays["reward"], arrays["done"])
                rows.append({"seed": seed, "operator": op, "abstraction": name,
                             "variables": " ".join(kept) + (" +neighbor(Dir,Q)" if extra else ""),
                             "rows": len(keys), **found})  # fmt: skip
    with (OUT / "boxworld.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["## Part 2. Box World: Ours' final abstraction against D-FOCI's, same rows", "",
             "Rows: Ours' final training (all rows). Median [min–max] over seeds. Conflict = a "
             "(phi(s), action) group whose rows disagree on the reward, the ending or phi(s').",
             "", "| operator | abstraction | variables (seed 3000) | abstract states | groups | "
             "rows per group | groups in conflict: reward / ending / phi(s') / any | share of "
             "rows in a conflicting group |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for op in ("pick_key", "unlock"):
        for name in ("Ours", "D-FOCI"):
            sel = [r for r in rows if r["operator"] == op and r["abstraction"] == name]
            g = lambda k, d=0, sel=sel: fmt([float(r[k]) for r in sel], d)  # noqa: E731
            lines.append(f"| {op} | {name} | {sel[0]['variables']} | {g('states')} | "
                         f"{g('groups')} | {g('rows_per_group', 1)} | {g('reward')} / "
                         f"{g('ending')} / {g('next')} / {g('any')} | "
                         f"{g('rows_in_conflict', 3)} |")  # fmt: skip
    kept = collections.Counter((r["operator"], r["variables"]) for r in rows
                               if r["abstraction"] == "Ours")  # fmt: skip
    lines += ["", "Ours' kept sets over the 10 seeds:", ""]
    lines += [f"- {op}: `{v}` in {n}/10" for (op, v), n in sorted(kept.items())]
    return lines


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    head = ["# Ours against the replay-control baselines", "",
            "Script: `scripts/dynabs_replay_compare.py` (stored records only).", ""]
    (OUT / "curves.md").write_text("\n".join(head + part1()) + "\n")
    (OUT / "boxworld.md").write_text("\n".join(head + part2()) + "\n")
    print((OUT / "curves.md").read_text())
    print((OUT / "boxworld.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
