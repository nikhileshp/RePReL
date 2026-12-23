"""Zero-shot success against wall-block size, from ``locality blocks`` (blocks*.json)."""

from __future__ import annotations

import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .locality import OUT

LABEL = {0: "offset only", 1: "offset + 4 neighbours (Ours)", 1.5: "offset + 8 neighbours",
         2: "offset + 5x5 patch"}
STYLE = {0: ("#8a8a8a", "s"), 1: ("#1b5fa8", "o"), 1.5: ("#c8641b", "^"), 2: ("#2d8a57", "D")}


def main() -> None:
    d = defaultdict(list)
    for f in sorted(OUT.glob("blocks*.json")):
        for o in json.loads(f.read_text()):
            d[o["train_maps"], o["radius"], o["block"]].append(o["success"])
    sizes = sorted({k[2] for k in d})
    seeds = {len(v) for v in d.values()}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, t in zip(axes, sorted({k[0] for k in d}), strict=False):
        for r, (color, mark) in STYLE.items():
            ys = np.array([d[t, r, w] for w in sizes])
            ax.errorbar(range(len(sizes)), ys.mean(1), ys.std(1), color=color, marker=mark,
                        capsize=2, label=LABEL[r])
        ax.set_xticks(range(len(sizes)), sizes)
        ax.set_title(f"{t} training maps", fontsize=11)
        ax.set_xlabel("cells per wall block (12 wall cells in total)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("success")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=9.5)
    fig.text(0.5, 0.005, f"Taxi pickup/drop, zero-shot on 60 new 8x8 maps; mean and s.d. over "
             f"{seeds.pop()} seeds", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(OUT / "blocks.png", dpi=200)


if __name__ == "__main__":
    main()
