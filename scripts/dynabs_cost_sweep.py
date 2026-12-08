"""Cost of the loop against steps per round, from the stored step-budget sweep (no runs).

Runs: ``results/dynabs/exp1/sweep/steps_<n>/runs/<1b|1g>_taxi_p<2|3>_<seed>.json`` (README 3b;
n = 2,000 to 100,000, seeds 3000-3004), their fitted final training
(``sweep/steps_<n>/fitted/``), missing edges from the answer key
(``partition/runs.csv``: ``missing_compared``, the count README 3b reports, and
``missing_among_needed``), D-FOCI from
``results/dynabs/dfoci_budget/fitted`` (50k, 75k, 100k steps, same seed).

Per run:

- success: the fitted final training's last evaluation (20 episodes); the run is **failed**
  when it is below 0.9;
- total loop steps: every round's steps + the final training. The 1b top-two retrainings
  (``retrain_top_two``) are a check run after the loop's result is fixed, not part of the
  loop; their steps are given beside it and not counted;
- ratio, two definitions of "the same success" (same seed; D-FOCI budgets 50k, 75k,
  100k): *match* (main), D-FOCI steps = smallest budget with fitted success >= the loop
  run's own success (the definition of ``summarise_dfoci_budget.py``); *solve* (secondary),
  smallest budget with fitted success >= 0.9. Failed runs have no ratio;
- redundant final retraining: the final training's steps when the final DBN of every
  operator equals the DBN trained in the last round (so the abstraction was already trained
  once; that round used the round's steps, the domain's schedule and seed ``[seed, r]``),
  else 0;
- counterfactual, for those runs only: the last round's learner as the final policy. Its
  success is its last evaluation (stored, every 5,000 steps, 20 episodes; its curve is
  written to ``last_round_curves.csv``); whether it equals the fitted final training's
  success; whether its evaluation history equals the stored final training's with the
  domain's schedule (the one with the same schedule and steps; the seeds differ:
  ``[seed, r]`` vs ``[seed, 1000]``); the loop cost without the final training (round
  steps only) and the ratio to match recomputed with that cost and the last round's
  success (failed when below 0.9).

Usage:
    uv run python scripts/dynabs_cost_sweep.py

Writes ``results/dynabs/cost_sweep/{runs.csv,last_round_curves.csv,summary.md,cost.png,
cost.pdf}``.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

EXP1 = Path("results/dynabs/exp1")
DFOCI = Path("results/dynabs/dfoci_budget/fitted")
OUT = Path("results/dynabs/cost_sweep")
STEPS = (2_000, 5_000, 10_000, 25_000, 100_000)
BUDGETS = (50_000, 75_000, 100_000)
SOLVED = 0.9
COLOUR = {"1b": "#257de0", "1g": "#f47230"}  # validated pair (README of curves script)
FONT = 14


def missing_edges() -> dict[tuple[str, str], tuple[int, int]]:
    with (EXP1 / "partition/runs.csv").open() as fh:
        return {(r["folder"], r["run"]): (int(r["missing_compared"]),
                                          int(r["missing_among_needed"]))
                for r in csv.DictReader(fh)}  # fmt: skip


def dfoci_steps(p: int, seed: int, level: float) -> int | None:
    for b in BUDGETS:
        rec = json.loads((DFOCI / f"dfoci_taxi_p{p}_b{b}_{seed}.json").read_text())
        if rec["final_success"] >= level:
            return b
    return None


def one(n: int, cond: str, p: int, seed: int, missing: dict) -> dict[str, Any]:
    folder = f"sweep/steps_{n}"
    run = f"{cond}_taxi_p{p}_{seed}"
    rec = json.loads((EXP1 / folder / "runs" / f"{run}.json").read_text())
    fitted = json.loads((EXP1 / folder / "fitted" / f"{run}.json").read_text())
    rounds = sum(r["steps"] for r in rec["rounds"])
    retrain = sum(r["determinism"]["steps"]
                  for r in (rec.get("top_two_retrained") or {}).get("runs", []) or [])  # fmt: skip
    final_steps = fitted["steps"]
    total = rounds + final_steps
    success = fitted["final_success"]
    failed = success < SOLVED
    solve, match = dfoci_steps(p, seed, SOLVED), dfoci_steps(p, seed, success)
    compared, needed = missing.get((folder, run), (None, None))
    last = rec["rounds"][-1]["trained_on"]
    same = all(rec["final"][op]["dbn"] == last.get(op) for op in rec["final"])
    return {"steps_per_round": n, "condition": cond, "passengers": p, "seed": seed,
            "rounds": len(rec["rounds"]), "success": success,
            "status": "failed" if failed else "solved",
            "missing_edges": compared, "missing_among_needed": needed,
            "round_steps": rounds,
            "top_two_retrain_steps": retrain, "final_steps": final_steps,
            "total_loop_steps": total, "dfoci_steps_solve": solve,
            "ratio": round(total / solve, 2) if (solve and not failed) else None,
            "dfoci_steps_match": match,
            "ratio_match": round(total / match, 2) if (match and not failed) else None,
            "final_equals_last_round": same,
            "redundant_final_steps": final_steps if same else 0,
            **counterfactual(rec, success, rounds, p, seed, same)}  # fmt: skip


def counterfactual(rec: dict[str, Any], final_success: float, rounds: int, p: int, seed: int,
                   same: bool) -> dict[str, Any]:
    """The last round's learner in place of the final training (runs with final = last)."""
    if not same:
        return {"last_round_success": None, "last_round_equals_final_success": None,
                "last_round_history_equals_final_domain": None, "cost_without_final": None,
                "last_round_status": None, "ratio_match_without_final": None}
    evals = rec["rounds"][-1]["evaluations"]
    succ = evals[-1]["success"]
    failed = succ < SOLVED
    match = dfoci_steps(p, seed, succ)
    return {"last_round_success": succ,
            "last_round_equals_final_success": succ == final_success,
            "last_round_history_equals_final_domain":
                evals == rec["final_training"]["evaluations"],
            "cost_without_final": rounds,
            "last_round_status": "failed" if failed else "solved",
            "ratio_match_without_final": round(rounds / match, 2) if (match and not failed)
            else None}  # fmt: skip


def cf(sub: list[dict[str, Any]]) -> str:
    """The counterfactual cells of one table row."""
    rs = [r for r in sub if r["final_equals_last_round"]]
    if not rs:
        return "- | - | - | - | - | - |"
    succ = [r["last_round_success"] for r in rs]
    return (f"{span(succ)} | {sum(r['last_round_equals_final_success'] for r in rs)}/{len(rs)} | "
            f"{sum(r['last_round_history_equals_final_domain'] for r in rs)}/{len(rs)} | "
            f"{statistics.median(r['cost_without_final'] for r in rs):,.0f} | "
            f"{sum(r['last_round_status'] == 'solved' for r in rs)}/{len(rs)} | "
            f"{span([r['ratio_match_without_final'] for r in rs if r['ratio_match_without_final'] is not None])} |")  # noqa: E501


def span(vals: list[float]) -> str:
    if not vals:
        return "-"
    return f"{statistics.median(vals):.2f} ({min(vals):.2f}-{max(vals):.2f})"


def plot(rows: list[dict[str, Any]]) -> list[Path]:
    plt.rcParams.update({"font.size": FONT, "axes.titlesize": FONT, "axes.labelsize": FONT,
                         "xtick.labelsize": FONT, "ytick.labelsize": FONT,
                         "legend.fontsize": FONT})
    panels = [("success", "final success (fitted)"),
              ("total_loop_steps", "total loop steps (thousands)"),
              ("ratio_match", "loop / D-FOCI steps (to match)"),
              ("missing_edges", "missing edges")]
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.6))
    xs = {n: i for i, n in enumerate(STEPS)}
    offset = {("1b", 2): -0.24, ("1b", 3): -0.08, ("1g", 2): 0.08, ("1g", 3): 0.24}
    rng = np.random.default_rng(0)
    for ax, (key, label) in zip(axes, panels, strict=True):
        for (cond, p), dx in offset.items():
            sub = [r for r in rows if r["condition"] == cond and r["passengers"] == p]
            for r in sub:
                x = xs[r["steps_per_round"]] + dx + rng.uniform(-0.04, 0.04)
                y = r[key]
                if key == "total_loop_steps":
                    y = y / 1000
                failed = r["status"] == "failed"
                if key == "ratio_match" and y is None:
                    y = -0.6  # the "failed" strip below the axis
                marker = "o" if p == 2 else "s"
                ax.scatter(x, y, s=46, marker="x" if failed else marker,
                           color=COLOUR[cond], facecolors=COLOUR[cond] if not failed else None,
                           linewidths=1.6, zorder=3)  # fmt: skip
        ax.set_xticks(range(len(STEPS)), [f"{n // 1000}k" if n >= 1000 else str(n)
                                          for n in STEPS])  # fmt: skip
        ax.set_xlabel("steps per round")
        ax.set_title(label)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[2].axhline(-0.6, color="#bbbbbb", linewidth=0.8)
    axes[2].set_ylim(-1.0, None)
    axes[2].set_yticks([-0.6, 0, 2, 4, 6, 8], ["failed", "0", "2", "4", "6", "8"])
    handles = [plt.Line2D([], [], marker=m, linestyle="", color=COLOUR[c], markersize=8,
                          label=f"{c} p{p}") for c in COLOUR for p, m in ((2, "o"), (3, "s"))]
    handles.append(plt.Line2D([], [], marker="x", linestyle="", color="#555555",
                              markersize=8, label="failed (success < 0.9)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    paths = [OUT / "cost.png", OUT / "cost.pdf"]
    for path in paths:
        fig.savefig(path, dpi=200)
    return paths


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    missing = missing_edges()
    rows = [one(n, c, p, s, missing) for n in STEPS for c in ("1b", "1g") for p in (2, 3)
            for s in range(3000, 3005)]  # fmt: skip
    with (OUT / "runs.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    md = ["# Loop cost vs steps per round (stored sweep, Taxi, seeds 3000-3004; no new run)", "",
          "Failed = fitted final success < 0.9. Ratio over solved runs only. Redundant final "
          "steps: final training whose abstraction (every operator's DBN) equals the last "
          "round's.", "",
          "Ratio *match* (main): D-FOCI's smallest budget reaching the loop run's own "
          "success; *solve* (secondary): reaching 0.9. Loop steps = rounds + final training; "
          "the 1b top-two retrainings are a post-run check, listed apart and not counted. "
          "Missing edges: `missing_compared` (as README 3b).", "",
          "Counterfactual columns (runs whose final DBNs equal the last round's): the last "
          "round's learner as the final policy, its success (last evaluation), how many equal "
          "the fitted final training's success, how many have the same evaluation history as "
          "the final training with the domain's schedule, the cost without the final "
          "training, and the ratio to match recomputed with them.", "",
          "| steps/round | cond. | p | solved / runs | success, median | total loop steps, "
          "median | ratio match, median (min-max) | ratio solve, median (min-max) | 1b top-two "
          "check steps, total | missing edges, total (runs with any) | runs with final = "
          "last round | redundant final steps, total | last-round success, median (min-max) "
          "| last round = final success | last-round history = final (domain sched.) | cost "
          "without final, median | solved without final | ratio match without final, median "
          "(min-max) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for n in STEPS:
        for c in ("1b", "1g"):
            for p in (2, 3):
                sub = [r for r in rows if (r["steps_per_round"], r["condition"],
                                           r["passengers"]) == (n, c, p)]  # fmt: skip
                ratio = span([r["ratio"] for r in sub if r["ratio"] is not None])
                ratio_m = span([r["ratio_match"] for r in sub if r["ratio_match"] is not None])
                miss = [r["missing_edges"] for r in sub if r["missing_edges"] is not None]
                md.append(
                    f"| {n:,} | {c} | {p} | {sum(r['status'] == 'solved' for r in sub)}/"
                    f"{len(sub)} | {statistics.median(r['success'] for r in sub)} | "
                    f"{statistics.median(r['total_loop_steps'] for r in sub):,.0f} | {ratio_m} | "
                    f"{ratio} | "
                    f"{sum(r['top_two_retrain_steps'] for r in sub):,} | "
                    f"{sum(miss)} ({sum(m > 0 for m in miss)}) | "
                    f"{sum(r['final_equals_last_round'] for r in sub)}/{len(sub)} | "
                    f"{sum(r['redundant_final_steps'] for r in sub):,} | {cf(sub)}")  # fmt: skip
    md += ["", "Per run: `runs.csv`; last-round curves: `last_round_curves.csv`. Figure: "
           "`cost.png` / `cost.pdf`."]
    curves = []
    for n in STEPS:
        for c in ("1b", "1g"):
            for p in (2, 3):
                for s in range(3000, 3005):
                    rec = json.loads((EXP1 / f"sweep/steps_{n}/runs/{c}_taxi_p{p}_{s}.json")
                                     .read_text())  # fmt: skip
                    last = rec["rounds"][-1]
                    curves += [{"steps_per_round": n, "condition": c, "passengers": p,
                                "seed": s, "round": last["round"], **e}
                               for e in last["evaluations"]]  # fmt: skip
    with (OUT / "last_round_curves.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(plot(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
