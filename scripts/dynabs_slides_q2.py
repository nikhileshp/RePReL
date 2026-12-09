"""Slide versions of the paper's Q2 curves (Figure 2: success vs environment steps; Figure 3:
success vs training trajectories). Same data, colours, mean +- standard error over 10 seeds
and matched budgets as ``scripts/dynabs_paper_curves.py``; only the layout changes: larger
fonts, no panel titles, one shared legend file, and the method named "Ours".

Reads the stored runs only (no training). Run with the loop the paper uses:
    CURVES_LOOP=warm_c PYTHONHASHSEED=0 uv run python scripts/dynabs_slides_q2.py

Writes ``results/slides_q2/``: figure2/figure3 (all panels, .pdf/.svg/.png at 300 dpi), one
file per panel (``figure2_taxi1.pdf`` ...), and ``legend.pdf/.svg/.png``.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import dynabs_paper_curves as curves  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

OUT = Path("results/slides_q2")
FONT = int(os.environ.get("SLIDE_FONT", "22"))  # points (labels, ticks, legend) at 8 x 4.5 in
PANEL = (8.0, 4.5)
# Paper figure -> x-axis of dynabs_paper_curves.
FIGURES = {"figure2": "steps", "figure3": "trajectories"}
SHORT = {"taxi_p1": "taxi1", "taxi_p2": "taxi2", "taxi_p3": "taxi3", "office": "office",
         "boxworld": "boxworld"}  # fmt: skip
CONDITIONS = curves.FIGURES["curves"]
EXTS = ("pdf", "svg", "png")


def style(ax: plt.Axes, axis: str) -> None:
    """Slide fonts and no title on one panel drawn by ``curves.draw``."""
    ax.set_title("")
    ax.set_xlabel(curves.AXES[axis][0], fontsize=FONT)
    ax.set_ylabel("success rate", fontsize=FONT)
    ax.tick_params(labelsize=FONT)
    if axis == "steps":
        # "100K" on the ticks instead of a separate "1e3" offset label.
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:.0f}K"))


def save(fig: plt.Figure, stem: str) -> None:
    """The figure as vector (PDF, SVG) and 300 dpi PNG, white background."""
    for ext in EXTS:
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    if os.environ.get("CURVES_LOOP") != "warm_c":
        raise SystemExit("set CURVES_LOOP=warm_c (the runs the paper's figures use)")
    # The method is "Ours" on slides; colours stay those of the paper.
    curves.NAMES["1d"] = ("Ours", curves.NAMES["1d"][1])
    OUT.mkdir(parents=True, exist_ok=True)
    for stem, axis in FIGURES.items():
        settings = list(curves.SETTINGS)
        fig, axes = plt.subplots(1, len(settings), figsize=(PANEL[0] * len(settings), PANEL[1]))
        for ax, setting in zip(axes, settings, strict=True):
            curves.draw(ax, setting, CONDITIONS, axis, None, stem)
            style(ax, axis)  # panels in the order of curves.SETTINGS, untitled
        fig.tight_layout()
        save(fig, stem)
        for setting in settings:
            fig, ax = plt.subplots(figsize=PANEL)
            curves.draw(ax, setting, CONDITIONS, axis, None, stem)
            style(ax, axis)
            fig.tight_layout()
            save(fig, f"{stem}_{SHORT[setting]}")
    # One legend for every panel.
    fig, ax = plt.subplots(figsize=PANEL)
    curves.draw(ax, "taxi_p1", CONDITIONS, "steps", None, "legend")
    handles, labels = ax.get_legend_handles_labels()
    plt.close(fig)
    names = [lb.split(" (n=")[0] for lb in labels]
    # legend: one row; legend_3col: two rows of three, for a narrow slide.
    for stem, ncol, size in (("legend", len(names), (12, 1.0)), ("legend_3col", 3, (8, 1.6))):
        fig = plt.figure(figsize=size)
        found = fig.legend(handles, names, loc="center", ncol=ncol, fontsize=FONT,
                           frameon=False)  # fmt: skip
        for line in found.get_lines():
            line.set_linewidth(4)
        save(fig, stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
