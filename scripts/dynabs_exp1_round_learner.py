"""The last round's learner against the final training, and learning curves, Taxi 1b/1g.

Reads stored records only; nothing is trained.

1. Per Taxi run (1, 2, 3 passengers, seeds 3000 to 3009): the success of the last round's
   learner (its last evaluation; the round trains on the final abstraction with the
   domain's schedule) next to the final training's: with the domain's schedule (the
   record), with the fitted schedule over 200 episodes (``llm/llama3.3-70b/subtasks/
   fitted``, all 30 runs) and with the fitted schedule over its 20-episode evaluation
   (``sweep/steps_100000/fitted``, seeds 3000 to 3004 for 2 and 3 passengers). 1b and 1g
   are checked to have the same rounds, evaluation by evaluation.
2. Learning curves, Taxi 2 and 3 passengers, on one axes: hand-written D-FOCI and the full
   ground state and the loop (1g; x = steps
   summed over rounds, y = success of the current round's learner). Median over the 10
   seeds, quartiles shaded; a loop point is drawn while at least half the runs have it.
   Drawn twice when the fitted-round runs exist: all with the domain's schedule
   (``reference``, ``runs``: ``round_learner_curves``) and all with the fitted schedule
   (``reference_fitted``, ``followups/fitted_rounds/runs``: ``round_learner_curves_fitted``).

Usage:
    uv run python scripts/dynabs_exp1_round_learner.py [--out results/dynabs/exp1]

Writes ``<out>/round_learner/summary.md``, ``<out>/round_learner/runs.json`` and
``<out>/figs/round_learner_curves{,_fitted}.{png,pdf}``.
"""

from __future__ import annotations

import argparse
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
from dynabs_plots_style import BLUE, GREY, ORANGE, PURPLE  # noqa: E402

from reprel.logging.runlog import note, run_log  # noqa: E402

SEEDS = range(3000, 3010)
PASSENGERS = (1, 2, 3)
CURVE_PASSENGERS = (2, 3)
CONDITIONS = {"dfoci": ("hand-written D-FOCI (fitted)", BLUE),
              "none": ("full ground state (fitted)", ORANGE),
              "loop": ("loop, round learners (domain schedule)", PURPLE)}  # fmt: skip
STYLE = {2: "-", 3: "--"}


def load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def round_curve(record: dict[str, Any]) -> list[tuple[int, float]]:
    """(steps summed over rounds, success) for every evaluation of every round."""
    points, before = [], 0
    for rnd in record["rounds"]:
        points += [(before + e["steps"], e["success"]) for e in rnd["evaluations"]]
        before += rnd["steps"]
    return points


def run_rows(out: Path) -> list[dict[str, Any]]:
    """One row per Taxi run: rounds, the last round's success and the final trainings'."""
    rows = []
    for p in PASSENGERS:
        for seed in SEEDS:
            name = f"taxi_p{p}_{seed}"
            b = load(out / f"llm/llama3.3-70b/runs/1b_{name}.json")
            g = load(out / f"runs/1g_{name}.json")
            if round_curve(b) != round_curve(g) or len(b["rounds"]) != len(g["rounds"]):
                raise ValueError(f"1b and 1g rounds differ for {name}")
            episodes = load(out / f"llm/llama3.3-70b/subtasks/fitted/1b_{name}.json")["episodes"]
            sweep = out / f"sweep/steps_100000/fitted/1b_{name}.json"
            rows.append({
                "passengers": p, "seed": seed, "rounds": len(b["rounds"]),
                "round_steps": [r["steps"] for r in b["rounds"]],
                "last_round_success": b["rounds"][-1]["evaluations"][-1]["success"],
                "final_domain_success": b["final_training"]["final_success"],
                "final_fitted_success_200": sum(e["success"] for e in episodes) / len(episodes),
                "final_fitted_success_20": load(sweep)["final_success"] if sweep.exists()
                else None,
            })  # fmt: skip
    return rows


def _median(values: list[float]) -> float:
    return float(statistics.median(values))


def summary(rows: list[dict[str, Any]]) -> str:
    """The markdown table of item 1, per setting and per run."""
    lines = [
        "# Last round's learner against the final training (Taxi, 1b = 1g)",
        "",
        "Last round: its learner trains on the final abstraction, 100,000 steps, domain "
        "schedule (0.75 to 0.01 over 2,000 episodes); success of its last evaluation (20 "
        "episodes, exploration 0.01). Final training: 100,000 steps on the same abstraction; "
        "domain schedule (record, 20 episodes), fitted schedule over 200 episodes "
        "(`llm/llama3.3-70b/subtasks/fitted`), fitted over its 20-episode evaluation "
        "(`sweep/steps_100000/fitted`, seeds 3000-3004, 2 and 3 passengers only). 1b and 1g "
        "have the same rounds in all 30 runs (checked evaluation by evaluation).",
        "",
        "| passengers | rounds | last round, median (min-max) | final, domain | "
        "final, fitted (200 ep.) | final, fitted (20 ep., 5 seeds) | "
        "runs last round = fitted (200 ep.) |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in PASSENGERS:
        mine = [r for r in rows if r["passengers"] == p]
        last = [r["last_round_success"] for r in mine]
        fit20 = [r["final_fitted_success_20"] for r in mine if r["final_fitted_success_20"]
                 is not None]  # fmt: skip
        same = sum(r["last_round_success"] == r["final_fitted_success_200"] for r in mine)
        rounds = sorted({r["rounds"] for r in mine})
        lines.append(
            f"| {p} | {'-'.join(map(str, rounds))} | {_median(last):.3f} ({min(last):.2f}-"
            f"{max(last):.2f}) | {_median([r['final_domain_success'] for r in mine]):.3f} | "
            f"{_median([r['final_fitted_success_200'] for r in mine]):.3f} | "
            f"{_median(fit20):.3f} | {same} of {len(mine)} |" if fit20 else
            f"| {p} | {'-'.join(map(str, rounds))} | {_median(last):.3f} ({min(last):.2f}-"
            f"{max(last):.2f}) | {_median([r['final_domain_success'] for r in mine]):.3f} | "
            f"{_median([r['final_fitted_success_200'] for r in mine]):.3f} | - | "
            f"{same} of {len(mine)} |"
        )  # fmt: skip
    lines += ["", "## Per run", "",
              "| passengers | seed | rounds | last round | final, domain | final, fitted (200 ep.) "
              "| final, fitted (20 ep.) |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        f20 = "-" if r["final_fitted_success_20"] is None else f"{r['final_fitted_success_20']:.2f}"
        lines.append(
            f"| {r['passengers']} | {r['seed']} | {r['rounds']} | {r['last_round_success']:.2f} "
            f"| {r['final_domain_success']:.2f} | {r['final_fitted_success_200']:.3f} | {f20} |"
        )
    return "\n".join(lines) + "\n"


def _band(curves: list[list[tuple[int, float]]]) -> tuple[np.ndarray, ...]:
    """Median x and median / quartiles of y at each evaluation index, while half the runs
    have that evaluation."""
    xs, med, lo, hi = [], [], [], []
    for k in range(max(len(c) for c in curves)):
        here = [c[k] for c in curves if len(c) > k]
        if 2 * len(here) < len(curves):
            break
        ys = [y for _, y in here]
        xs.append(statistics.median(x for x, _ in here))
        med.append(statistics.median(ys))
        lo.append(float(np.percentile(ys, 25)))
        hi.append(float(np.percentile(ys, 75)))
    return np.array(xs), np.array(med), np.array(lo), np.array(hi)


# The curves of one figure: (reference folder, loop run folder, schedule words, file name).
DOMAIN_CURVES = ("reference", "runs", "domain schedule", "round_learner_curves")
FITTED_CURVES = ("reference_fitted", "followups/fitted_rounds/runs", "fitted schedule",
                 "round_learner_curves_fitted")  # fmt: skip
NAMES = {"dfoci": "hand-written D-FOCI", "none": "full ground state",
         "loop": "loop (1g), learner of the current round"}  # fmt: skip


def curves_figure(out: Path, figs: Path, curves: tuple[str, str, str, str]) -> list[Path]:
    """One axes, colour by condition, line style by passengers; 1600 x 900, no title."""
    references, loop_runs, words, name = curves
    plt.rcParams.update({"font.size": 18})
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    loop_end = 0.0
    for p in CURVE_PASSENGERS:
        for cond, (_, colour) in CONDITIONS.items():
            if cond == "loop":
                curves_found = [round_curve(load(out / loop_runs / f"1g_taxi_p{p}_{s}.json"))
                                for s in SEEDS]  # fmt: skip
            else:
                files = [out / references / f"{cond}_taxi_p{p}_{s}.json" for s in SEEDS]
                curves_found = [[(e["steps"], e["success"]) for e in load(f)["evaluations"]]
                                for f in files]  # fmt: skip
            x, med, lo, hi = _band(curves_found)
            if cond == "loop":
                loop_end = max(loop_end, float(x[-1]))
            ax.plot(x, med, STYLE[p], color=colour, linewidth=3, marker="o" if cond != "loop"
                    else None, markersize=8,
                    label=NAMES[cond] if p == CURVE_PASSENGERS[0] else None)  # fmt: skip
            ax.fill_between(x, lo, hi, color=colour, alpha=0.12, linewidth=0)
    # A dotted line where each later round of the loop starts (rounds of 100,000 steps).
    # (A round's last evaluation lies a little past its 100,000 steps: no line there.)
    for k in range(1, round(loop_end / 100_000)):
        ax.axvline(k * 100_000, color=GREY, linestyle=":", linewidth=2)
        ax.text(k * 100_000 + 2_000, 0.9, f"round {k} starts", color="#555555", fontsize=18,
                va="center")  # fmt: skip
    ax.set_xlabel("environment steps (loop: summed over rounds)" if "domain" in words else
                  "environment steps (loop: summed over logged rounds; the counting runs, "
                  "as many again, not shown)")  # fmt: skip
    ax.set_ylabel("success (20 evaluation episodes)")
    ax.set_ylim(-0.03, 1.03)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")
    ax.grid(True, alpha=0.3)
    legend = ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.6), fontsize=18,
                       frameon=True, title=f"all: {words}\nsolid = 2 passengers, dashed = 3",
                       title_fontsize=18)  # fmt: skip
    legend._legend_box.align = "left"  # noqa: SLF001
    fig.tight_layout()
    paths = [figs / f"{name}.png", figs / f"{name}.pdf"]
    for path in paths:
        fig.savefig(path, dpi=100)
        note(f"wrote {path}")
    plt.close(fig)
    return paths


def fitted_round_rows(out: Path) -> list[dict[str, Any]]:
    """Per run of 1g with fitted rounds (section 3d): rounds, the last round's success and
    the final trainings'; the 1g run of the same seed (domain-schedule rounds) beside it."""
    rows = []
    for p in CURVE_PASSENGERS:
        for seed in SEEDS:
            name = f"1g_taxi_p{p}_{seed}"
            fitted = load(out / FITTED_CURVES[1] / f"{name}.json")
            plain = load(out / "runs" / f"{name}.json")
            rows.append({
                "passengers": p, "seed": seed, "git_hash": fitted["git_hash"],
                "rounds": len(fitted["rounds"]), "rounds_domain_1g": len(plain["rounds"]),
                "same_final_dbn_as_1g": fitted["final"] == plain["final"],
                "last_round_success": fitted["rounds"][-1]["evaluations"][-1]["success"],
                "final_fitted_success": fitted["final_training"]["final_success"],
                "final_domain_success": fitted["final_training_domain_schedule"]["final_success"],
                "logged_round_steps": sum(r["steps"] for r in fitted["rounds"]),
                "counting_run_steps": settings_steps(fitted) * len(fitted["rounds"]),
            })  # fmt: skip
    return rows


def step_round_rows(out: Path) -> list[dict[str, Any]]:
    """Per run of 1g with step rounds (section 3h), next to the same seed's fitted-rounds run:
    rounds, the last round's success and return, environment steps of all rounds, round 0's
    steps and DBN, and the final trainings (run for comparison, not counted)."""
    rows = []
    for p in CURVE_PASSENGERS:
        for seed in SEEDS:
            name = f"1g_taxi_p{p}_{seed}"
            step = load(out / "followups/step_rounds/runs" / f"{name}.json")
            fitted = load(out / FITTED_CURVES[1] / f"{name}.json")
            last = step["rounds"][-1]["evaluations"][-1]
            rows.append({
                "passengers": p, "seed": seed, "git_hash": step["git_hash"],
                "rounds": len(step["rounds"]), "rounds_fitted": len(fitted["rounds"]),
                "same_final_dbn_as_fitted": step["final"] == fitted["final"],
                "round0_same_as_fitted": round0_dbns(step) == round0_dbns(fitted),
                "last_round_success": last["success"], "last_round_return": last["return"],
                "final_fitted_success": step["final_training"]["final_success"],
                "round_steps": sum(r["steps"] for r in step["rounds"]),
                "round0_steps": step["rounds"][0]["steps"],
                "fitted_round_steps_with_counting": sum(r["steps"] for r in fitted["rounds"])
                + settings_steps(fitted) * len(fitted["rounds"]),
            })  # fmt: skip
    return rows


def round0_dbns(record: dict[str, Any]) -> dict[str, Any]:
    """Round 0's DBN after the update, per operator (the candidate trained on)."""
    cands = record["rounds"][0]["candidates"]
    return {op: [c["after"] for c in found] for op, found in cands.items()}


def settings_steps(record: dict[str, Any]) -> int:
    """Steps of one round's learner (its counting run has as many)."""
    return int(record["settings"]["steps_per_round"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/dynabs/exp1"))
    args = parser.parse_args(argv)
    folder = args.out / "round_learner"
    folder.mkdir(parents=True, exist_ok=True)
    with run_log("dynabs_exp1_round_learner", folder, argv):
        rows = run_rows(args.out)
        (folder / "runs.json").write_text(json.dumps(rows, indent=1) + "\n")
        (folder / "summary.md").write_text(summary(rows))
        note(f"wrote {folder / 'summary.md'}")
        curves_figure(args.out, args.out / "figs", DOMAIN_CURVES)
        if (args.out / FITTED_CURVES[1]).exists():
            curves_figure(args.out, args.out / "figs", FITTED_CURVES)
            fitted_rows = fitted_round_rows(args.out)
            path = folder / "fitted_rounds.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(fitted_rows[0]))
                writer.writeheader()
                writer.writerows(fitted_rows)
            note(f"wrote {path}")
        if (args.out / "followups/step_rounds/runs").exists():
            step_rows = step_round_rows(args.out)
            path = folder / "step_rounds.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(step_rows[0]))
                writer.writeheader()
                writer.writerows(step_rows)
            note(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
