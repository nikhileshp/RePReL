"""Plot CraftWorld Q3 DQN curves from results/archive/forge_dec14/craftworld/dqn_q3/*/progress.jsonl
(mean over the seeds available per condition, shaded min-max)."""
import glob
import warnings
import json
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D = "results/archive/forge_dec14/craftworld/dqn_q3"
NAMES = {"forge": "FORGE", "expert": "Expert-written", "none": "No abstraction",
         "refinedrop": "Refine+Drop", "refine50k": "Refine only"}
out = sys.argv[1] if len(sys.argv) > 1 else f"{D}/q3_craftworld.png"
runs = defaultdict(list)
for f in glob.glob(f"{D}/*/progress.jsonl"):
    m = re.fullmatch(r"(\w+?)_(\d+)", f.split("/")[-2])
    if not m or m.group(1) not in NAMES:
        continue
    pts = []
    for line in open(f):  # a resumed run re-logs points after its last checkpoint
        q = json.loads(line)
        pts = [p for p in pts if p["step"] < q["step"]] + [q]
    if len(pts) > 1:
        runs[m.group(1)].append(pts)
grid = np.arange(0, 2_000_001, 20_000)
fig, ax = plt.subplots(figsize=(6, 3.6))
rows = []
warnings.simplefilter("ignore", RuntimeWarning)
for k in NAMES:
    if k not in runs:
        continue
    ys = []
    for pts in runs[k]:
        s = np.array([p["step"] for p in pts]); y = np.array([p["success"] for p in pts])
        # 5-point moving average per seed, then interpolate onto the grid (NaN past the end)
        ys_s = np.array([y[max(0, i - 4):i + 1].mean() for i in range(len(y))])  # trailing 5
        yi = np.interp(grid, s, ys_s, right=np.nan)
        ys.append(yi)
    Y = np.array(ys)
    mean = np.nanmean(Y, 0)
    ax.plot(grid / 1e6, mean, label=f"{NAMES[k]} ({len(ys)} seed{'s' if len(ys) > 1 else ''})",
            lw=2.2 if k == "forge" else 1.4)
    if len(ys) > 1:
        ax.fill_between(grid / 1e6, np.nanmin(Y, 0), np.nanmax(Y, 0), alpha=0.15)
    finals = [np.mean([p["success"] for p in pts[-5:]]) for pts in runs[k]]
    rows.append((NAMES[k], len(ys), max(p[-1]["step"] for p in runs[k]) / 1e6, np.mean(finals)))
ax.set_xlabel("environment steps (millions)")
ax.set_ylabel("success rate (5-eval moving avg.)")
ax.set_ylim(0, 1); ax.set_xlim(0, 2)
ax.set_title("CraftWorld, build house, DQN", fontsize=10)
ax.legend(fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(out, dpi=150)
for r in rows:
    print(f"{r[0]:16s} seeds {r[1]}  up to {r[2]:.2f}M  last-5 mean {r[3]:.2f}")
