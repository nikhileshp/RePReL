"""Plots of the step-budget sweep, from ``sweep/summary.json`` (no run).

Writes into ``<sweep>/figs/`` a PNG (1600 x 900), an SVG and a CSV of the plotted numbers:

- ``sweep_missing``: missing edges at the end against steps per round, mean over the seeds
  with min-max bars, 1b and 1g; one panel per Taxi setting;
- ``first_pair_cdf``: the 100,000-step runs (1b and 1g pooled), share of added edges whose
  first one-suspect pair came by a step, one line per Taxi setting, with the share at
  2,000, 5,000, 10,000 and 25,000 steps;
- ``sweep_success``: final success with the fitted schedule, median with min-max bars.

With ``--slides`` it writes instead ``<sweep>/figs/slides/sweep_missing.{png,pdf,csv}``,
for slides: 12 x 6.75 in, every text element at least 14 pt, and next to the sweep's rule
(stop at the first quiet round) the patience-3 runs (``followups/patience3``: 10,000 and
25,000 steps per round only). The default outputs are not touched.

Usage:
    uv run python scripts/dynabs_exp1_sweep_plots.py [--sweep results/dynabs/exp1/sweep]
        [--slides]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLOURS = {"1b": "#C0392B", "1g": "#2E7D32"}
LABELS = {"1b": "1b (Llama start)", "1g": "1g (empty start)"}
SETTINGS = {"taxi_p2": "Taxi, 2 passengers", "taxi_p3": "Taxi, 3 passengers"}
MARKS = (2_000, 5_000, 10_000, 25_000)
plt.rcParams.update({"font.size": 20, "axes.labelsize": 22, "xtick.labelsize": 19,
                     "ytick.labelsize": 19, "legend.fontsize": 19})  # fmt: skip


def save(fig: Any, folder: Path, name: str, header: list[str], rows: list[list[Any]]) -> None:
    fig.savefig(folder / f"{name}.png", dpi=100)
    fig.savefig(folder / f"{name}.svg")
    plt.close(fig)
    with (folder / f"{name}.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def per_budget(data: dict[str, list[dict[str, Any]]], field: str, how: str,
               folder: Path, name: str, ylabel: str) -> None:  # fmt: skip
    budgets = sorted(int(b) for b in data)
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), sharey=True)
    rows = []
    for ax, (setting, label) in zip(axes, SETTINGS.items(), strict=True):
        for i, condition in enumerate(("1b", "1g")):
            centre, low, high = [], [], []
            for b in budgets:
                values = [r[field] for r in data[str(b)]
                          if r["setting"] == setting and r["condition"] == condition]  # fmt: skip
                c = statistics.mean(values) if how == "mean" else statistics.median(values)
                centre.append(c)
                low.append(c - min(values))
                high.append(max(values) - c)
                rows.append([setting, condition, b, how, round(c, 4), min(values), max(values),
                             len(values)])  # fmt: skip
            # Side by side, so that equal values of 1b and 1g stay visible.
            xs = [b * (0.94 if i == 0 else 1.06) for b in budgets]
            ax.errorbar(xs, centre, yerr=[low, high], color=COLOURS[condition], marker="o",
                        markersize=10, linewidth=3, capsize=8, elinewidth=2,
                        label=LABELS[condition])  # fmt: skip
        ax.set_xscale("log")
        ax.set_xticks(budgets, [f"{b // 1000}k" for b in budgets])
        ax.minorticks_off()
        ax.set_xlabel(f"Steps per round ({label})")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(loc="best")
    fig.tight_layout()
    save(fig, folder, name, ["setting", "condition", "steps_per_round", "statistic", "value",
                             "min", "max", "runs"], rows)  # fmt: skip


def first_pair_cdf(data: dict[str, list[dict[str, Any]]], folder: Path) -> None:
    fig, ax = plt.subplots(figsize=(16, 9))
    rows: list[list[Any]] = []
    styles = {"taxi_p2": ("#1F4E79", "-"), "taxi_p3": ("#7F4F24", "-")}
    for setting, label in SETTINGS.items():
        steps = sorted(s for r in data["100000"] if r["setting"] == setting
                       for s in r["first_steps"] if s is not None)  # fmt: skip
        n = len(steps)
        ys = [(i + 1) / n for i in range(n)]
        colour, line = styles[setting]
        ax.step(steps, ys, where="post", color=colour, linestyle=line, linewidth=3,
                label=f"{label} ({n} added edges)")  # fmt: skip
        for s, y in zip(steps, ys, strict=True):
            rows.append([setting, s, round(y, 4)])
        # Taxi 2 p. labels left of the dashed line and above, Taxi 3 p. right and below.
        offset = (-62, 12) if setting == "taxi_p2" else (10, -30)
        for mark in MARKS:
            share = sum(s <= mark for s in steps) / n
            rows.append([setting, f"share by {mark}", round(share, 4)])
            ax.annotate(f"{share:.2f}", (mark, share), xytext=offset, textcoords="offset points",
                        color=colour, fontsize=18, fontweight="bold",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})  # fmt: skip
    for mark in MARKS:
        ax.axvline(mark, color="grey", linestyle="--", linewidth=1.5)
        ax.text(mark, 1.02, f"{mark // 1000}k", ha="center", fontsize=18,
                transform=ax.get_xaxis_transform())  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlabel("Step of the added edge's first one-suspect pair (100,000-step rounds)")
    ax.set_ylabel("Share of added edges found by that step")
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, folder, "first_pair_cdf", ["setting", "step", "share"], rows)


SLIDE_FONT = {
    "font.size": 15,
    "axes.labelsize": 16,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 14,
    "legend.title_fontsize": 14,
}
RULES = {"first": "stop at the first quiet round", "patience3": "patience 3, cap 10"}


def slides_missing(data: dict[str, list[dict[str, Any]]], patience: list[dict[str, Any]],
                   folder: Path) -> None:  # fmt: skip
    """Missing edges at the end against steps per round, both stopping rules, for slides."""
    budgets = sorted(int(b) for b in data)
    rows: list[list[Any]] = []
    with plt.rc_context(SLIDE_FONT):
        fig, axes = plt.subplots(1, 2, figsize=(12, 6.75), sharey=True)
        for ax, (setting, label) in zip(axes, SETTINGS.items(), strict=True):
            for rule, marker, style in (("first", "o", "-"), ("patience3", "s", "--")):
                for i, condition in enumerate(("1b", "1g")):
                    xs, centre, low, high = [], [], [], []
                    for b in budgets:
                        found = (data[str(b)] if rule == "first" else
                                 [r for r in patience if r["budget"] == b])  # fmt: skip
                        values = [r["missing"] for r in found
                                  if r["setting"] == setting and r["condition"] == condition]
                        if not values:
                            continue
                        c = statistics.mean(values)
                        shift = (0.88, 0.96, 1.04, 1.12)[2 * (rule == "patience3") + i]
                        xs.append(b * shift)
                        centre.append(c)
                        low.append(c - min(values))
                        high.append(max(values) - c)
                        rows.append([setting, RULES[rule], condition, b, round(c, 4),
                                     min(values), max(values), len(values)])  # fmt: skip
                    ax.errorbar(xs, centre, yerr=[low, high], color=COLOURS[condition],
                                marker=marker, markersize=8, linewidth=2.5, linestyle=style,
                                capsize=5, elinewidth=1.5,
                                label=f"{LABELS[condition]}, {RULES[rule]}")  # fmt: skip
            ax.set_xscale("log")
            ax.set_xticks(budgets, [f"{b // 1000}k" for b in budgets])
            ax.minorticks_off()
            ax.set_xlabel(f"steps per round ({label})")
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("missing edges at the end (mean, min-max)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 1.0))  # fmt: skip
        fig.tight_layout(rect=(0, 0, 1, 0.84))
        for suffix in ("png", "pdf"):
            fig.savefig(folder / f"sweep_missing.{suffix}", dpi=100)
        plt.close(fig)
    with (folder / "sweep_missing.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["setting", "rule", "condition", "steps_per_round", "mean", "min",
                         "max", "runs"])  # fmt: skip
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sweep", default="results/dynabs/exp1/sweep")
    parser.add_argument("--slides", action="store_true",
                        help="only the slide version of the missing-edges plot, in figs/slides")
    args = parser.parse_args(argv)
    sweep = Path(args.sweep)
    data = json.loads((sweep / "summary.json").read_text())
    if args.slides:
        patience = json.loads((sweep.parent / "followups/patience3/detail.json").read_text())
        folder = sweep / "figs" / "slides"
        folder.mkdir(parents=True, exist_ok=True)
        slides_missing(data, patience["per_run"], folder)
        return 0
    folder = sweep / "figs"
    folder.mkdir(exist_ok=True)
    per_budget(data, "missing", "mean", folder, "sweep_missing", "Missing edges at the end")
    first_pair_cdf(data, folder)
    per_budget(data, "success_fitted", "median", folder, "sweep_success",
               "Final success (fitted schedule)")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
