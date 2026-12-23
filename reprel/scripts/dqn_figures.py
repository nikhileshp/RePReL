"""Paper-style figures for the DQN runs (dqn4: Box World, dqn5: Taxi)."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from reprel.scripts.paper_figures import (  # noqa: E402
    BLUE, GREEN, PURPLE, RED, YELLOW, legend_above, panel, save,
)

NAMES = [("trim", "TRIM (ours)", GREEN), ("dfoci", "D-FOCI (expert)", RED),
         ("plain", "TRIM without derived nodes", BLUE), ("ground", "Grounded TRIM", YELLOW),
         ("none", "No abstraction", PURPLE)]


def curves(pattern: str, key: str) -> list[list[dict]]:
    out = []
    for f in sorted(glob.glob(pattern)):
        out += [r[key] for r in json.loads(Path(f).read_text()) if r.get(key)]
    return out


def main(out: str = "/mnt/project-files/paper/figures") -> None:
    o = Path(out)
    d4, d5 = "results/archive/largo/dqn4", "results/archive/largo/dqn5"
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), dpi=200, sharey=True)
    panel(axes[0], [(lab, curves(f"{d5}/taxi_{n}_*/curves.json", "points"), c, "-")
                    for n, lab, c in NAMES], 500_000, "Taxi (3 passengers)")
    panel(axes[1], [(lab, curves(f"{d4}/A_boxworld_{n}_*/curves.json", "points"), c, "-")
                    for n, lab, c in NAMES], 500_000, "Box World (2 boxes)")
    axes[0].set_ylabel("Success rate")
    legend_above(fig, axes)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, o / "dqn_learning")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), dpi=200, sharey=True)
    panel(axes[0], [(lab, curves(f"{d4}/B_warm_{n}_*/curves.json", "target_points"), c, "-")
                    for n, lab, c in NAMES], 300_000, "3 boxes, warm start from 2 boxes")
    panel(axes[1], [(lab, rs, c, "-") for n, lab, c in NAMES
                    if (rs := curves(f"{d4}/B_scratch_{n}_*/curves.json", "points"))],
          300_000, "3 boxes, from scratch")
    axes[0].set_ylabel("Success rate")
    legend_above(fig, axes)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, o / "dqn_transfer_boxworld")


if __name__ == "__main__":
    main()
