"""Paper figure: Taxi ``pickup(P)`` as a two-slice DBN, D-FOCI against LARGO's learned DBN.

Each panel: the variables at step t (left), at step t+1 (middle), and the operator's reward
R and termination beta (right), which depend on next-step variables.

- D-FOCI: RePReL Table 1 (``reprel/dfoci/taxi.yaml``): the movement statement
  {at(taxi,L), move(Dir), wall(L,Dir)} -> at(taxi,L)'; the pickup statement
  {at(taxi,L), at(P,L), in(P,taxi)} -> in(P,taxi)'; R_o and beta from in(P,taxi)'.
- LARGO: the final DBN of condition 1d (the same in all 30 Taxi runs; edges into the drawn
  targets from ``final.pickup.dbn``): at(taxi,L)' <- {a, at(taxi,L)};
  at(P,L)' <- {a, at(P,L), at(taxi,L)}; in(P,taxi)' <- {a, at(P,L), at(taxi,L)}.
  R and beta from in(P,taxi)': checked on the stored rows, where R and beta are a function
  of next-step in(P,taxi) (and of next-step at(P,L)) in every row file with one passenger
  (30 of 30); with two or three passengers a pickup at another passenger's depot ends the
  subtask, which no variable of P shows (for D-FOCI as well).
  in(P,taxi) at step t is not kept: it is false throughout pickup(P).

Usage:
    uv run python scripts/dynabs_dbn_example_figure.py
Writes a preview, ``results/dynabs/exp1/figs/dbn_pickup.png``; the paper's figure is the
TikZ file ``paper/Figures/dbn_pickup.tex`` with the same edges.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

ROOT = Path(__file__).resolve().parents[1]
ROWS = {"at(taxi,L)": 0, "at(P,L)": 1, "in(P,taxi)": 2, "wall(L,Dir)": 3, "a": 4}
X_NOW, X_NEXT, X_OUT = 0.0, 1.55, 2.85
GREY, INK, ACCENT = "#9a9a9a", "#222222", "#c0392b"

# (parents, target) per panel; targets are next-step variables or R / beta.
DFOCI = {
    "now": ["at(taxi,L)", "at(P,L)", "in(P,taxi)", "wall(L,Dir)", "a"],
    "next": ["at(taxi,L)", "in(P,taxi)"],
    "edges": [("at(taxi,L)", "at(taxi,L)"), ("a", "at(taxi,L)"), ("wall(L,Dir)", "at(taxi,L)"),
              ("at(taxi,L)", "in(P,taxi)"), ("at(P,L)", "in(P,taxi)"),
              ("in(P,taxi)", "in(P,taxi)")],
    "out": ["in(P,taxi)"],
}  # fmt: skip
LARGO = {
    "now": ["at(taxi,L)", "at(P,L)", "a"],
    "next": ["at(taxi,L)", "at(P,L)", "in(P,taxi)"],
    "edges": [("at(taxi,L)", "at(taxi,L)"), ("a", "at(taxi,L)"),
              ("a", "at(P,L)"), ("at(P,L)", "at(P,L)"), ("at(taxi,L)", "at(P,L)"),
              ("a", "in(P,taxi)"), ("at(P,L)", "in(P,taxi)"), ("at(taxi,L)", "in(P,taxi)")],
    "out": ["in(P,taxi)"],
}  # fmt: skip


def node(ax: Axes, x: float, y: float, text: str, kept: bool = True) -> Any:
    """A rounded box with the variable's name; returns the text artist (arrows attach to it)."""
    return ax.text(x, y, text, ha="center", va="center", fontsize=7, family="monospace",
            color=INK if kept else GREY,
            bbox={"boxstyle": "round,pad=0.25", "fc": "white",
                  "ec": INK if kept else GREY, "ls": "-" if kept else "--", "lw": 0.8})  # fmt: skip


def arrow(ax: Axes, source: Any, target: Any, colour: str = INK) -> None:
    """An edge from the right edge of one box to the left edge of another."""
    ax.annotate("", xy=(0.0, 0.5), xycoords=target, xytext=(1.0, 0.5), textcoords=source,
                arrowprops={"arrowstyle": "-|>", "lw": 0.6, "color": colour,
                            "shrinkA": 2, "shrinkB": 2, "mutation_scale": 6})  # fmt: skip


def panel(ax: Axes, dbn: dict, title: str) -> None:
    """One two-slice DBN."""
    y = {name: -row for name, row in ROWS.items()}
    now = {name: node(ax, X_NOW, y[name], name if name != "a" else "action a",
                      kept=name in dbn["now"])
           for name in ROWS}  # fmt: skip
    nxt = {name: node(ax, X_NEXT, y[name], name + "'") for name in dbn["next"]}
    out = {"R": node(ax, X_OUT, -1.0, "R"), "beta": node(ax, X_OUT, -2.4, "β")}
    fig = ax.figure
    fig.canvas.draw()  # the boxes need a size before arrows can attach to them
    for parent, target in dbn["edges"]:
        arrow(ax, now[parent], nxt[target])
    for parent in dbn["out"]:
        for name in ("R", "beta"):
            arrow(ax, nxt[parent], out[name], ACCENT)
    ax.text(X_NOW, 0.8, "step t", ha="center", fontsize=7, color=GREY)
    ax.text(X_NEXT, 0.8, "step t+1", ha="center", fontsize=7, color=GREY)
    ax.set_title(title, fontsize=8)
    ax.set_xlim(-0.65, 3.25)
    ax.set_ylim(-4.6, 1.2)
    ax.axis("off")


def main() -> int:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    panel(axes[0], DFOCI, "D-FOCI (expert), pickup(P)")
    panel(axes[1], LARGO, "LARGO (learned), pickup(P)")
    fig.tight_layout(pad=0.3)
    # The paper uses the TikZ version (paper/Figures/dbn_pickup.tex); this is a preview.
    for path in (ROOT / "results/dynabs/exp1/figs/dbn_pickup.png",):
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=250)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
