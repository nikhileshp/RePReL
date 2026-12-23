"""Transfer figure (Dec 14): Taxi 3 -> 4 passengers (500k + 500k vs 500k scratch, tab18) and
Box World 2 -> 3 boxes (3M + 3M vs 3M scratch, tab15/tab16). FORGE (final) and Expert-written,
warm solid, scratch dashed; curves on the target size only. Tabular, 5 seeds.
  uv run python reprel/scripts/forge_transfer_plot.py"""
import glob
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path("results/archive/forge_dec14/runs")
BASE = {"dfoci": "dfoci", "keep": "keep", "ground": "ground", "none": "none"}
PANELS = [("Taxi: 3 \u2192 4 passengers", "tx4", {"forge": "forge", **BASE}, 1),
          ("Box World: 2 \u2192 3 boxes", "tr3", {"forge": "dev", **BASE}, 5)]
# Grounded names the training objects: warm start only.
LINES = [("forge", "FORGE", "#1b7f3b"), ("dfoci", "Expert-written", "#d62728"),
         ("keep", "Refine only", "#1f77b4"), ("ground", "Grounded", "#e6a700"),
         ("none", "No abstraction", "#7b3294")]


def curve(files, key, w):
    series = [json.load(open(f))[0][key] for f in files]
    n = min(map(len, series))
    x = np.array([st.median(s[i]["step"] for s in series) for i in range(n)])
    y = np.array([[s[i]["success"] for i in range(n)] for s in series])
    if w > 1:
        k = np.ones(w) / w
        y = np.array([np.convolve(r, k, mode="valid") for r in y])
        x = x[w - 1:]
    sd = y.std(0, ddof=1) if len(series) > 1 else np.zeros(y.shape[1])
    return x, y.mean(0), sd, len(series)


fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), constrained_layout=True)
seeds = set()
for ax, (title, pre, names, w) in zip(axes, PANELS):
    for key, label, c in LINES:
        for mode, ck, ls, lab in [("warm", "target_points", "-", "warm start"),
                                  ("scratch", "points", "--", "from scratch")]:
            files = sorted(glob.glob(str(R / f"{pre}_{mode}_{names[key]}_s*/curves.json")))
            if not files:
                continue
            x, m, sd, n = curve(files, ck, w)
            seeds.add(n)
            ax.plot(x, m, ls, color=c, lw=1.7, label=f"{label}, {lab}",
                    zorder=5 if key == "forge" else 2)
            ax.fill_between(x, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=c, alpha=0.12, lw=0)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("steps on the larger task")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("success rate")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=8, loc="outside right center")
sub = f"{seeds.pop()} seeds" if len(seeds) == 1 else "seeds: see text"
fig.suptitle(f"Transfer, tabular Q-learning, mean ± SD over {sub}", fontsize=10)
out = Path("results/archive/forge_dec14/paper/figures/transfer")
fig.savefig(f"{out}.png", dpi=200)
fig.savefig(f"{out}.pdf")
print(out)
