"""Box World FORGE variants only (Dec 14): new Test vs earlier Test vs card_free, tabular 3M,
5 seeds, curves smoothed by a running mean over 5 evaluations, y zoomed.
  uv run python reprel/scripts/forge_variants_plot.py"""
import glob
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path("results/archive/forge_dec14/runs")
LINES = [("New Test: pick_key 1124 + unlock 1084", "tab3m_forgestrict", "#1b7f3b", "-"),
         ("Earlier Test: pick_key 1867 + unlock 635", "tab3m_forgebfB", "#d95f02", "--"),
         ("card_free: pick_key 1615 + unlock 635", "tab3m_forgedev", "#7570b3", ":"),
         ("Grounded", "tab3m_ground", "#999999", "-."),
         ("Expert-written", "tab3m_dfoci", "#d62728", "-")]
W = 5
fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
for label, run, c, ls in LINES:
    series = [json.load(open(f))[0]["points"] for f in sorted(glob.glob(str(R / f"{run}_s*/curves.json")))]
    n = min(map(len, series))
    x = np.array([st.median(s[i]["step"] for s in series) for i in range(n)])
    y = np.array([[s[i]["success"] for i in range(n)] for s in series])
    k = np.ones(W) / W
    ys = np.array([np.convolve(r, k, mode="valid") for r in y])
    xs = x[W - 1:]
    m, sd = ys.mean(0), ys.std(0, ddof=1)
    ax.plot(xs, m, ls, color=c, lw=1.8, label=f"{label} ({len(series)} seeds)")
    ax.fill_between(xs, m - sd, m + sd, color=c, alpha=0.12, lw=0)
ax.set_ylim(0.4, 1.0)
ax.set_xlabel("environment steps")
ax.set_ylabel(f"success rate (running mean of {W} evals)")
ax.set_title("Box World, tabular, 2 boxes: FORGE variants\nmean ± SD over 5 seeds", fontsize=10)
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="lower right")
out = Path("results/archive/forge_dec14/paper/figures/bw_forge_variants.png")
fig.savefig(out, dpi=200)
print(out)
