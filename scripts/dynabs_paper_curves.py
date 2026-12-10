"""Success against training trajectories for the paper's Q2 and Q3 (stored records only).

One panel per setting (Taxi with 1, 2 and 3 passengers, Office World, Box World). The x axis
is the number of training episodes (trajectories) the method has used so far; the y axis is
the greedy success rate of the evaluations stored with every run (Taxi loop runs and Office,
Box World: 20 episodes per evaluation; Taxi reference rows: every 20,000 steps).

- **Full state**, **D-FOCI** and **LLM only** (round 0 of the 1d runs, never refined):
  ``exp1/replay_control`` (plan R8), the abstraction held fixed but trained as Ours is: the
  matched budget cut into 100K-step segments, each a new learner warm-started by 10 offline
  sweeps over every earlier step, then trained online with the domain's schedule. Set
  ``CURVES_BASELINES=matched_budget`` for the single learners without replay.
- **Loop conditions** (\\method = 1d, add-only = 1b, empty start = 1g): every learner a run
  trains is counted. Round 0's learner, then round 1's, ..., then the final training, each
  placed after the trajectories of everything before it. Each round starts a fresh learner,
  so the curve drops at a round's start; that is the cost of refinement. Box World: the
  coarsest tie rule (1b, 1g: ``boxworld/coarsest``; 1d: ``boxworld/coarsest_1d``).

Per condition: mean over seeds and the standard error, on a grid of trajectory counts. A
run counts at a point once it has its first evaluation there and keeps its last value after
its last evaluation; the curve is drawn up to the median of the runs' last points (a dot).

Usage:
    uv run python scripts/dynabs_paper_curves.py

Writes ``results/dynabs/exp1/figs/paper_curves/<loop>/`` (``no_replay/`` below it with
``CURVES_BASELINES=matched_budget``): the figures and ``curves.csv``.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_plots_style import BLUE, GREEN, GREY, ORANGE, PURPLE, RED, plt

EXP1 = Path("results/dynabs/exp1")
SETTINGS = {"taxi_p1": "Taxi, 1 passenger", "taxi_p2": "Taxi, 2 passengers",
            "taxi_p3": "Taxi, 3 passengers", "office": "Office World",
            "boxworld": "Box World (6x6)"}  # fmt: skip
NAMES = {"none": ("No abstraction (full state)", GREY), "dfoci": ("D-FOCI (expert)", BLUE),
         "1d": ("LARGO", RED), "1b": ("Add-only", ORANGE), "1g": ("Empty start", GREEN),
         "llm": ("LLM only", PURPLE)}  # fmt: skip
FIGURES = {"curves": ("none", "dfoci", "llm", "1g", "1b", "1d")}
GRID = 400

Curve = list[tuple[float, float]]


# Baselines trained as Ours is (plan R8, ``replay_control``): the matched budget cut into
# 100K segments, each warm-started by 10 offline sweeps over the earlier segments' steps.
# ``CURVES_BASELINES=matched_budget`` draws the single-learner runs without replay instead.
BASELINES = os.environ.get("CURVES_BASELINES", "replay_control")
OUT = (EXP1 / "figs/paper_curves" / os.environ.get("CURVES_LOOP", "fresh")
       / ("" if BASELINES == "replay_control" else "no_replay"))


def reference_files(setting: str, abstraction: str) -> list[Path]:
    """The baseline runs of one setting: full state, D-FOCI or LLM only."""
    return sorted((EXP1 / BASELINES).glob(f"{abstraction}_{setting}_*.json"))


def old_reference_files(setting: str, abstraction: str) -> list[Path]:
    """The 100,000-step reference runs (kept for comparison; not drawn)."""
    # Each panel compares learners trained under one schedule: Taxi's loop runs have their
    # final training with the domain's schedule, so its reference rows are those of
    # ``reference`` (domain's schedule); Office and Box World use the fitted schedule
    # throughout (``reference_grid`` and the loop runs' final training).
    folder = "reference" if setting.startswith("taxi") else "reference_grid"
    return sorted((EXP1 / folder).glob(f"{abstraction}_{setting}_*.json"))


# Loop runs to draw: "fresh" (a new learner every round, the stored main runs) or "warm_c"
# (warm start C between rounds and into the final training, plan R7).
LOOP = os.environ.get("CURVES_LOOP", "fresh")


def loop_files(setting: str, condition: str, loop: str | None = None) -> list[Path]:
    """The stored loop runs of one setting and condition."""
    if (loop or LOOP) == "warm_c":
        return sorted((EXP1 / "warm_c/runs").glob(f"{condition}_{setting}_*.json"))
    if setting.startswith("taxi"):
        folder = EXP1 if condition == "1g" else EXP1 / "llm/llama3.3-70b"
    elif setting == "office":
        folder = EXP1 / "office"
    else:
        folder = EXP1 / ("boxworld/coarsest_1d" if condition == "1d" else "boxworld/coarsest")
    return sorted((folder / "runs").glob(f"{condition}_{setting}_*.json"))


# x-axes: environment steps (budgets are matched in steps) or training trajectories (each
# panel cut at LARGO's median total, so every condition has the same trajectory budget).
AXES = {"steps": ("environment steps", "steps"), "trajectories": ("training trajectories",
                                                                  "episodes")}  # fmt: skip


def points(evaluations: Sequence[dict[str, Any]], offset: float, key: str) -> Curve:
    """(x so far, success) of a list of stored evaluations; ``key`` steps or episodes."""
    return [(offset + e[key], e["success"]) for e in evaluations]


def chained(record: dict[str, Any], key: str) -> Curve:
    """Every learner of a loop run in order, each after the steps or trajectories before it."""
    curve: Curve = []
    offset = 0.0
    for rnd in record["rounds"]:
        curve += points(rnd["evaluations"], offset, key)
        offset += rnd["evaluations"][-1][key]
    # The final training under the domain's schedule, as every other learner drawn.
    final = record.get("final_training_domain_schedule") or record["final_training"]
    if final.get("schedule", "domain") != "domain" and "evaluations" not in final:
        raise ValueError("no final training with the domain's schedule")
    return curve + points(final["evaluations"], offset, key)


def curves(setting: str, condition: str, key: str) -> list[Curve]:
    """One curve per seed."""
    if condition in ("none", "dfoci", "llm"):
        return [points(json.loads(p.read_text())["evaluations"], 0.0, key)
                for p in reference_files(setting, condition)]  # fmt: skip
    return [chained(json.loads(p.read_text()), key) for p in loop_files(setting, condition)]


def on_grid(found: list[Curve], grid: np.ndarray) -> np.ndarray:
    """Runs x grid: the last success at or before each point (NaN before the first)."""
    table = np.full((len(found), len(grid)), np.nan)
    for i, curve in enumerate(found):
        xs = np.array([x for x, _ in curve])
        ys = np.array([y for _, y in curve])
        at = np.searchsorted(xs, grid, side="right") - 1
        table[i] = np.where(at >= 0, ys[np.clip(at, 0, None)], np.nan)
    return table


def summarise(setting: str, condition: str, key: str,
              limit: float | None = None) -> dict[str, Any] | None:  # fmt: skip
    """Mean, standard error and drawn range of one condition, up to ``limit`` if given."""
    found = [c for c in curves(setting, condition, key) if c]
    if not found:
        return None
    end = float(np.median([c[-1][0] for c in found]))
    if limit is not None:
        end = min(end, limit)
    grid = np.linspace(0.0, end, GRID)
    table = on_grid(found, grid)
    counted = (~np.isnan(table)).sum(axis=0)
    # Points where at least half of the runs have an evaluation; the others are not drawn.
    half = counted >= (len(found) + 1) // 2
    table = table[:, half]
    mean = np.nanmean(table, axis=0)
    se = np.nanstd(table, axis=0) / np.sqrt(counted[half])
    grid = grid[half]
    return {"grid": grid, "mean": mean, "se": se, "runs": len(found),
            "end": end}  # fmt: skip


def draw(ax: Any, setting: str, conditions: Sequence[str], axis: str,
         rows: list[dict[str, Any]] | None, name: str) -> None:
    """One setting's curves on ``ax``, a line per condition; rows for the CSV if given."""
    xlabel, key = AXES[axis]
    largo = summarise(setting, "1d", key)
    limit = largo["end"] if axis == "trajectories" and largo is not None else None
    for condition in conditions:
        found = summarise(setting, condition, key, limit)
        if found is None:
            continue
        label, colour = NAMES[condition]
        ax.plot(found["grid"], found["mean"], color=colour, lw=1.4,
                label=f"{label} (n={found['runs']})")  # fmt: skip
        low, high = found["mean"] - found["se"], found["mean"] + found["se"]
        ax.fill_between(found["grid"], low, high, color=colour, alpha=0.18, lw=0)
        ax.plot(found["grid"][-1:], found["mean"][-1:], "o", color=colour, ms=3)
        if rows is not None:
            rows += [{"figure": name, "setting": setting, "condition": condition,
                      "x": axis, "value": round(float(x), 1), "mean": round(float(m), 4),
                      "se": round(float(s), 4), "runs": found["runs"]}
                     for x, m, s in zip(found["grid"], found["mean"], found["se"],
                                        strict=True)]  # fmt: skip
    ax.set_title(SETTINGS[setting], fontsize=9)
    ax.set_xlabel(xlabel, fontsize=8)
    if axis == "steps":
        ax.ticklabel_format(axis="x", style="sci", scilimits=(3, 3))
        ax.xaxis.get_offset_text().set_fontsize(7)
    ax.set_ylim(-0.03, 1.03)
    ax.tick_params(labelsize=7)


def figure(name: str, conditions: Sequence[str], axis: str, rows: list[dict[str, Any]]) -> None:
    """One figure: a panel per setting, a line per condition; then each panel on its own
    (``single/<name>_<setting>.pdf``, with its legend)."""
    fig, axes = plt.subplots(1, len(SETTINGS), figsize=(3.0 * len(SETTINGS), 3.0), sharey=True)
    for ax, setting in zip(axes, SETTINGS, strict=True):
        draw(ax, setting, conditions, axis, rows, name)
    axes[0].set_ylabel("success rate", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [lb.split(" (n=")[0] for lb in labels], loc="lower center",
               ncol=len(conditions), fontsize=8, frameon=False)  # fmt: skip
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    (OUT / "single").mkdir(exist_ok=True)
    for setting in SETTINGS:
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        draw(ax, setting, conditions, axis, None, name)
        ax.set_ylabel("success rate", fontsize=8)
        handles, labels = ax.get_legend_handles_labels()
        # Below the axes, so that no curve is hidden.
        fig.legend(handles, [lb.split(" (n=")[0] for lb in labels], loc="lower center",
                   ncol=3, fontsize=6.5, frameon=False)  # fmt: skip
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        for ext in ("pdf", "png"):
            fig.savefig(OUT / "single" / f"{name}_{setting}.{ext}", dpi=200)
        plt.close(fig)


def main() -> int:
    rows: list[dict[str, Any]] = []
    for name, conditions in FIGURES.items():
        for axis in AXES:
            figure(f"{name}_{axis}", conditions, axis, rows)
    with (OUT / "curves.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
