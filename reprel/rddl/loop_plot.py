"""Plot the loop ablation from results/studies/loop_ablation/summary.json.

    python -m reprel.rddl.loop_plot
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path("results/studies/loop_ablation")
LOOK = {"on/loop": ("coordinates, counterexamples", "#1F2A44", "-", "o"),
        "on/noloop": ("coordinates, no counterexamples", "#4C8BC8", "-", "s"),
        "off/loop": ("no coordinates, counterexamples", "#C8553D", "--", "o"),
        "off/noloop": ("no coordinates, no counterexamples", "#E3A587", "--", "s")}
MAPS = {"four_w3+four_w4": "new 4x4", "five": "5x5", "six_open": "6x6 open",
        "six_walls": "6x6 walls"}


def main() -> int:
    rows = [r for r in json.loads((ROOT / "summary.json").read_text())["table"] if r["local_only"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 1.7]})
    for i, r in enumerate(rows):
        name, col, ls, mk = LOOK[r["condition"]]
        a.plot([1, 2, 3], r["runs_safe_by_round"], ls, marker=mk, color=col, label=name,
               zorder=5 - i)
        b.bar([m + 0.2 * (i - 1.5) for m in range(4)],
              [r["held_out"]["zero_shot"][t] for t in MAPS], 0.18, color=col, label=name)
    a.set(xticks=[1, 2, 3], ylim=(-0.2, 5.2), xlabel="round",
          ylabel="runs with a 0-unsafe abstraction (of 5)", title="Safe on the training maps")
    b.set(xticks=range(4), ylim=(0, 1.05), ylabel="success", title="Zero-shot on new maps")
    b.set_xticklabels(MAPS.values())
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*b.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(ROOT / "loop.png", dpi=200)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
