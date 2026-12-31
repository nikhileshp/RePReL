"""One stage against three stages on the fresh maps, every run: python results/studies/sample_efficiency/plot_test.py OUT.png"""

import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STEPS, C = (100, 300, 1000, 3000), {"fixed": "#b8602b", "staged": "#2a6fbb"}
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), sharey=True, layout="constrained")
for ax, (d, title) in zip(axes, (("goldminer", "Gold Miner"), ("craftworld", "CraftWorld")), strict=True):
    x = json.load(open(f"results/studies/sample_efficiency/test/{d}.json"))
    sets = sorted({k.split("|")[1] for k in x})
    for m, name, off in (("fixed", "One stage", -.1), ("staged", "Three stages", .1)):
        y = np.array([[np.mean([np.mean(x[f"{m}_{b}k_run{n}|{t}|{s}"]) for t in sets for s in range(5)])
                       for b in STEPS] for n in range(5)])
        at = np.arange(4)
        ax.plot(at + off, y.T, "o", color=C[m], alpha=.35, ms=5, mew=0)
        ax.plot(at + off, y.mean(0), "-", color=C[m], lw=2, marker="_", ms=14, mew=2.5, label=name)
    ax.set_title(title, fontsize=11)
    ax.set_xticks(at, ["100k", "300k", "1M", "3M"])
    ax.set_xlabel("Environment steps per run")
    ax.set_ylim(-.04, 1.05)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Whole task solved, larger maps")
axes[1].legend(loc="lower right", frameon=False)
fig.supxlabel("Dots: 5 runs. Lines: their mean. 32 maps per size, 3 sizes, no learning on them.", fontsize=8, color="#555")
fig.savefig(sys.argv[1], dpi=200)
