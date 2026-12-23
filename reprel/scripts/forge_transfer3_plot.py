"""Box World transfer to 3 boxes (Dec 14): warm = 3M on 2 boxes then 3M on 3 boxes (curve of the
3-box phase), scratch = 3M on 3 boxes. Tabular, 5 seeds (Nick's server, tab15/tab16).
  uv run python reprel/scripts/forge_transfer3_plot.py"""
import glob
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path("results/archive/forge_dec14/runs")
V = [("strict", "FORGE\n(pick_key 1124, unlock 1084)"),
     ("bfB", "Earlier Test\n(pick_key 1867, unlock 635)"),
     ("dev", "card_free\n(pick_key 1615, unlock 635)"),
     ("dfoci", "Expert-written")]
W = 5


def curve(files, key):
    series = [json.load(open(f))[0][key] for f in files]
    n = min(map(len, series))
    x = np.array([st.median(s[i]["step"] for s in series) for i in range(n)])
    y = np.array([[s[i]["success"] for i in range(n)] for s in series])
    k = np.ones(W) / W
    y = np.array([np.convolve(r, k, mode="valid") for r in y])
    return x[W - 1:], y.mean(0), y.std(0, ddof=1), len(series)


fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True, constrained_layout=True)
for ax, (v, title) in zip(axes, V):
    for mode, key, c, ls, lab in [("warm", "target_points", "#1b7f3b", "-", "warm start (3M on 2 boxes first)"),
                                  ("scratch", "points", "#d95f02", "--", "from scratch")]:
        x, m, sd, n = curve(sorted(glob.glob(str(R / f"tr3_{mode}_{v}_s*/curves.json"))), key)
        ax.plot(x, m, ls, color=c, lw=1.7, label=f"{lab} ({n} seeds)")
        ax.fill_between(x, m - sd, m + sd, color=c, alpha=0.15, lw=0)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("steps on 3 boxes")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 1)
axes[0].set_ylabel(f"success, 3 boxes (running mean of {W} evals)")
axes[0].legend(fontsize=7, loc="lower right")
fig.suptitle("Box World transfer to 3 boxes, tabular, mean ± SD over 5 seeds", fontsize=10)
out = Path("results/archive/forge_dec14/paper/figures/bw_transfer3_variants")
fig.savefig(f"{out}.png", dpi=200)
fig.savefig(f"{out}.pdf")
print(out)
