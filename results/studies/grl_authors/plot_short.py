"""python plot_short.py FOLDER: success by the number of steps between a task's start and its end,
without training on the test maps and after 50,000 steps on them. Mean of the two test sets of a
domain, then of the seeds; the band is the lowest and highest seed. Without Office, whose rules
change."""

import json
import re
import sys
from pathlib import Path

import numpy as np
from plot import HERE, LEARNERS, NAMES, plt, save

DOMAINS = ("craftworld", "minigrid", "goldminer", "dungeon")
ROWS = (("zero", "No training on\nthese maps"), ("few", "After 50,000 steps\non these maps"))


def main(out: Path) -> None:
    runs: dict = {}
    for f in (HERE / "runs/through").glob("*_goal_short*.json"):
        dom, mode, n = re.match(r"([a-z]+)_([a-z]+)_s\d_goal_short(\d+)", f.name).groups()
        r = json.loads(f.read_text())
        runs.setdefault((dom, mode, int(n)), []).append({
            "zero": np.mean([x["done"] for x in r["zero"].values()]),
            "few": np.mean([x[-1] for x in r["few"].values()]),
            "random": np.mean([x["done"] for t, x in r["random"].items() if t != "training"])})
    lengths = (2, 4, 8, 16)
    fig, axes = plt.subplots(2, len(DOMAINS), figsize=(7.0, 4.0), sharex=True, sharey=True,
                             layout="constrained")
    for row, (what, title) in zip(axes, ROWS, strict=True):
        for ax, dom in zip(row, DOMAINS, strict=True):
            for mode, (label, color, line, mark) in LEARNERS.items():
                y = [[r[what] for r in runs[dom, mode, n]] for n in lengths]
                ax.fill_between(lengths, [min(v) for v in y], [max(v) for v in y], color=color,
                                alpha=.18, lw=0)
                ax.plot(lengths, [np.mean(v) for v in y], line, marker=mark, ms=4, lw=1.5,
                        color=color, label=f"GRL, {label.lower()}", clip_on=False)
                print(dom, mode, what, [(n, len(v), round(float(np.mean(v)), 2))
                                        for n, v in zip(lengths, y, strict=True)])
            chance = [np.mean([r["random"] for m in LEARNERS for r in runs[dom, m, n]])
                      for n in lengths]
            ax.plot(lengths, chance, ":", lw=1.5, color="#6B6B6B", label="Random actions")
            ax.set_xscale("log", base=2)
            ax.set(ylim=(0, 1.02), xticks=lengths, xticklabels=lengths)
            ax.minorticks_off()
        row[0].set_ylabel(f"{title}\n\nSuccess rate")
    for ax, dom in zip(axes[0], DOMAINS, strict=True):
        ax.set_title(NAMES[dom], loc="left")
    fig.supxlabel("Steps from the start of the task to its end", fontsize=9)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    save(fig, out / "grl_short_tasks")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
