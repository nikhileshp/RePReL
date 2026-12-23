"""One training state and two new ones that look the same to phi = (sign of the offset to P, next
cell toward P free): the best move transfers to one and not to the other. Every claim drawn is
asserted on the exact optimal actions first.

    python -m reprel.rddl.story_plot OUT.png
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np

from . import locality
from .locality import DIRS, PRIMS

NAVY, GREEN, RED, WALL = "#1F2A44", "#2E8B57", "#C8553D", "#5B6475"
CASES = [("four_w0", (2, 2)), ("five", (3, 3)), ("five", (1, 3))]
GOAL = (0, 0)


def state(name: str, taxi: tuple) -> tuple:
    free, goals = locality.layout(name)
    rows = locality.Rows([free], [goals])
    cells = [tuple(map(int, x)) for x in zip(*np.nonzero(free), strict=False)]
    i = [tuple(g) for g in goals].index(GOAL) * len(cells) + cells.index(taxi)
    coarse = tuple(int(np.asarray(c)[i]) for n in ("sign_dr", "sign_dc", "free_toward")
                   for c in PRIMS[n](rows))
    return free, coarse, tuple(locality.phi(rows, 2, 1)[i].tolist()), rows.opt[i]


def main() -> int:
    tr, _ = locality.taxi_sets()
    train_fine = {tuple(x) for x in locality.phi(tr, 2, 1).tolist()}
    got = [state(*c) for c in CASES]
    assert len({g[1] for g in got}) == 1  # the same abstract state under the coarse phi
    col = np.stack([np.asarray(c).astype(int) for f in ("sign_dr", "sign_dc", "free_toward")
                    for c in PRIMS[f](tr)], 1)
    mem = (col == np.array(got[0][1])).all(1)
    assert tr.opt[mem][:, 0].all()  # up is optimal in every training member
    assert [np.nonzero(g[3])[0].tolist() for g in got] == [[0], [0], [1]]
    assert got[0][2] in train_fine
    assert got[1][2] not in train_fine  # with all 4 neighbours this state is new
    text = [("Training map", "Learned move: up", NAVY),
            ("New map: the learned move works", "Best move: up", GREEN),
            ("Same new map: the learned move fails", "Learned move: up. Best move: down", RED)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9))
    for ax, (_, taxi), g, (title, sub, colour) in zip(axes, CASES, got, text, strict=True):
        n = len(g[0])
        for r in range(n):
            for c in range(n):
                ax.add_patch(plt.Rectangle((c, r), 1, 1, ec="#C9CED8", lw=1,
                                           fc="white" if g[0][r, c] else WALL))
        for (dr, dc), colr in [((-1, 0), RED if colour == RED else GREEN)] + (
                [((1, 0), GREEN)] if colour == RED else []):
            y, x = taxi[0] + .5, taxi[1] + .5
            ax.annotate("", (x + dc, y + dr * 1.05), (x + dc * .3, y + dr * .3),
                        arrowprops={"arrowstyle": "-|>", "lw": 2.5, "color": colr})
        for (r, c), t, f in ((GOAL, "P", "#E0A030"), (taxi, "taxi", NAVY)):
            ax.add_patch(plt.Circle((c + .5, r + .5), .33, fc=f, ec="none", zorder=3))
            ax.text(c + .5, r + .5, t, ha="center", va="center", color="white", zorder=4,
                    fontsize=8 if t == "taxi" else 11)
        ax.set(xlim=(0, n), ylim=(n, 0), aspect="equal", xticks=[], yticks=[])
        ax.set_title(title, color=colour, fontsize=12)
        ax.set_xlabel(sub, fontsize=11)
        ax.spines[:].set_color("#C9CED8")
    fig.suptitle("Same abstract state in all three: P is up and left, up is free, left is blocked",
                 fontsize=12, y=.99)
    fig.tight_layout()
    fig.savefig(sys.argv[1], dpi=200, bbox_inches="tight")
    return 0


assert DIRS[0] == (-1, 0) and DIRS[1] == (1, 0)

if __name__ == "__main__":
    raise SystemExit(main())
