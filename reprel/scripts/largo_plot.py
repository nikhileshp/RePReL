"""Learning curves from ``largo_learn``'s curves.json: success rate vs steps, median over
seeds with the min-max range shaded, one line per condition (legend + end labels).

Usage:
    uv run python -m reprel.scripts.largo_plot results/largo/learn/taxi/curves.json \
        --title "Taxi, 3 passengers" --out results/largo/learn/taxi/curves.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

# Categorical slots 1, 2, 3, 7 of the validated default palette, fixed per condition.
COLORS = {
    "largo": "#257de0",
    "reprel_dfoci": "#f47230",
    "reprel_none": "#00b894",
    "largo_dropped": "#6a4ce2",
    "largo_fixed": "#6a4ce2",
}
LABELS = {
    "largo": "learned, model-irrelevant (ours)",
    "reprel_dfoci": "hand D-FOCI",
    "reprel_none": "no abstraction",
    "largo_dropped": "learned + a*-drop (ours)",
    "largo_fixed": "learned + fixed-size substitute (ours)",
}
TEXT, GRID = "#191919", "#e5e5e5"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("curves")
    parser.add_argument("--title", default="")
    parser.add_argument("--metric", default="success", choices=("success", "return"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    runs = json.loads(Path(args.curves).read_text())
    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=200)
    drawn: dict[bytes, str] = {}
    for cond in [c for c in COLORS if any(r["condition"] == c for r in runs)]:
        series = [r["points"] for r in runs if r["condition"] == cond]
        steps = np.array(sorted({p["step"] for s in series for p in s}))
        # Seeds evaluate at slightly different steps: interpolate each onto a common grid.
        steps = np.linspace(0, max(p["step"] for s in series for p in s), 60)
        grid = np.array(
            [
                np.interp(steps, [p["step"] for p in s], [p[args.metric] for p in s])
                for s in series
            ]
        )
        med = np.median(grid, axis=0)
        key = med.round(6).tobytes()
        same = drawn.get(key)
        ax.fill_between(steps, grid.min(0), grid.max(0), color=COLORS[cond], alpha=0.12, lw=0)
        label = f"{LABELS[cond]} ({len(series)} seeds)"
        if same is not None:
            label += f", identical to {LABELS[same]}"
        ax.plot(
            steps, med, color=COLORS[cond], lw=2, label=label,
            ls=(0, (4, 3)) if same is not None else "-",
        )
        drawn.setdefault(key, cond)
    ax.set_xlabel("environment steps", color=TEXT, fontsize=8)
    ax.set_ylabel("success rate" if args.metric == "success" else "return", color=TEXT, fontsize=8)
    ax.set_title(args.title, color=TEXT, fontsize=9)
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(colors="#666666", labelsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k" if x else "0")
    )
    ax.set_ylim(-0.02, 1.02) if args.metric == "success" else None
    ax.legend(
        fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1
    )
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
