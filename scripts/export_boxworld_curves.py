"""Box World learning curves of every stored condition, as CSV, and one figure.

Reads every record under ``results/dynabs/exp1/boxworld/<rule folder>/runs/*.json``
(rule folders: ``persist2``, ``coarsest``, ``coarsest_1d``, ``1c``). No training.

Writes to ``results/dynabs/exp1/boxworld/curves/``:

- ``final_training.csv``: the reported final training (fitted schedule, 100,000 steps) of
  each run, one row per evaluation: rule, condition, seed, eval index, steps, episodes,
  success, return;
- ``rounds.csv``: the same for the learner of every loop round (domain schedule);
- ``final_training_success.png`` / ``.pdf``: success of the final training, median over
  seeds (line) and min-max (band), one panel per tie rule; text at least 14 pt.

Evaluations are aggregated by their index (every 5,000 steps; the k-th evaluation falls
within a few hundred steps of k x 5,000 in every run). The x axis is the nominal step.

Usage:
    uv run python scripts/export_boxworld_curves.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BASE = Path("results/dynabs/exp1/boxworld")
OUT = BASE / "curves"
# (folder, rule label) and the panel each rule goes to.
FOLDERS = {"persist2": "(i) persist2", "coarsest": "(ii) coarsest",
           "coarsest_1d": "(ii) coarsest", "1c": "(iii) Llama picks"}
PANELS = ["(i) persist2", "(ii) coarsest", "(iii) Llama picks"]
# Colour follows the start condition (validated: 1b, 1g, 1d pass every pair, light mode).
COLOUR = {"1b": "#257de0", "1g": "#f47230", "1d": "#00b894", "1c": "#ee7fac"}
LABEL = {"1b": "1b LLM start", "1g": "1g empty start", "1d": "1d LLM start + removal",
         "1c": "1c LLM start, LLM tie pick"}
EVERY = 5_000
FONT = 14


def records() -> list[tuple[str, str, dict[str, Any]]]:
    found = []
    for folder, rule in FOLDERS.items():
        for path in sorted((BASE / folder / "runs").glob("*.json")):
            found.append((folder, rule, json.loads(path.read_text())))
    return found


def rows_of(folder: str, rule: str, rec: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    base = {"folder": folder, "tie_rule": rule, "condition": rec["condition"],
            "seed": rec["seed"]}
    final = [{**base, "schedule": rec["final_training"].get("schedule", "domain"),
              "eval_index": i + 1, **e}
             for i, e in enumerate(rec["final_training"]["evaluations"])]
    rounds = [{**base, "round": r["round"], "eval_index": i + 1, **e}
              for r in rec["rounds"] for i, e in enumerate(r["evaluations"])]
    return final, rounds


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(final: list[dict[str, Any]]) -> list[Path]:
    plt.rcParams.update({"font.size": FONT, "axes.titlesize": FONT, "axes.labelsize": FONT,
                         "xtick.labelsize": FONT, "ytick.labelsize": FONT,
                         "legend.fontsize": FONT})
    curves: dict[tuple[str, str], dict[int, dict[int, float]]] = defaultdict(
        lambda: defaultdict(dict))
    for r in final:
        curves[(r["tie_rule"], r["condition"])][r["eval_index"]][r["seed"]] = r["success"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    for ax, panel in zip(axes, PANELS, strict=True):
        for (rule, cond), by_index in sorted(curves.items()):
            if rule != panel:
                continue
            idx = sorted(by_index)
            vals = [list(by_index[i].values()) for i in idx]
            x = np.array(idx) * EVERY / 1000
            med = np.array([np.median(v) for v in vals])
            ax.fill_between(x, [min(v) for v in vals], [max(v) for v in vals],
                            color=COLOUR[cond], alpha=0.15, linewidth=0)
            # 1d's final trainings equal 1g's (same histories, every seed): dashed, on top.
            ax.plot(x, med, color=COLOUR[cond], linewidth=2.5 if cond == "1d" else 2,
                    linestyle=(0, (4, 3)) if cond == "1d" else "-", zorder=4 if cond == "1d" else 3,
                    label=f"{LABEL[cond]} (n={len(vals[-1])})"
                    + (", = 1g" if cond == "1d" else ""))
        ax.set_title(panel)
        ax.set_xlabel("final-training steps (thousands)")
        ax.set_ylim(0, 1)
        ax.set_xlim(0, 100)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(loc="upper left", frameon=False)
    axes[0].set_ylabel("success (median; band: min-max)")
    fig.tight_layout()
    paths = [OUT / "final_training_success.png", OUT / "final_training_success.pdf"]
    for p in paths:
        fig.savefig(p, dpi=200)
    return paths


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    final, rounds = [], []
    for folder, rule, rec in records():
        f, r = rows_of(folder, rule, rec)
        final += f
        rounds += r
    write(OUT / "final_training.csv", final)
    write(OUT / "rounds.csv", rounds)
    paths = plot(final)
    runs = sorted({(r["folder"], r["condition"], r["seed"]) for r in final})
    print(f"{len(runs)} runs; wrote {OUT / 'final_training.csv'}, {OUT / 'rounds.csv'}, "
          f"{', '.join(map(str, paths))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
