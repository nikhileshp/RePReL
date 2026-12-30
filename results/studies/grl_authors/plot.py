"""python plot.py FOLDER: GRL's learning curves (few_50k: runs/, few_1m: few/). Without Office,
whose rules change. The seeds, the measure and the maps belong in the caption."""

import json
import re
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
NAMES = {"craftworld": "CraftWorld", "minigrid": "MiniGrid", "boxworld": "Box World",
         "goldminer": "Gold Miner", "taxi": "Taxi", "dungeon": "Dungeon World"}
LEARNERS = {"operators": ("Per operator", "#1F5FA8", "-", "o"),
            "whole": ("Whole task", "#C8511B", "--", "s")}
SHADES = (("#1F5FA8", "-", "o"), ("#C8511B", "--", "s"), ("#3A7D44", ":", "^"))
SIZES = {"craftworld": "10x10 12x12 14x14", "minigrid": "12x12 16x16 20x20",
         "goldminer": "8x8 10x10 12x12"}
mpl.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300,
    "savefig.bbox": "tight"})


def few_50k(out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.2), sharex=True, sharey=True,
                             layout="constrained")
    for ax, (dom, name) in zip(axes.flat, NAMES.items(), strict=True):
        for mode, (label, color, line, mark) in LEARNERS.items():
            fs = sorted((HERE / "runs/through").glob(f"{dom}_{mode}_s?_goal.json"))
            assert len(fs) == 5, (dom, mode, len(fs))
            y = np.array([np.mean(list(json.loads(f.read_text())["few"].values()), 0) for f in fs])
            x = np.arange(y.shape[1]) * 5
            ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=.18, lw=0)
            ax.plot(x, y.mean(0), line, marker=mark, ms=3.5, lw=1.5, color=color, label=label,
                    clip_on=False)
            print(dom, mode, "50k", y[:, -1].round(2), y[:, -1].mean().round(3))
        ax.set_title(name, loc="left")
        ax.set(xlim=(0, 50.5), ylim=(0, 1.02), xticks=range(0, 51, 10))
    fig.supxlabel("Training steps on the test maps (thousands)", fontsize=9)
    fig.supylabel("Success rate", fontsize=9)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    save(fig, out / "grl_few_shot_50k")


def few_1m(out: Path) -> None:
    runs: dict = {}
    for f in sorted((HERE / "few/through").glob("*_s0_goal_*new.json")):
        dom, mode = re.match(r"([a-z]+)_([a-z]+)_s0", f.name).groups()
        r = json.loads(f.read_text())
        if dom in NAMES:
            runs.setdefault((dom, mode), {})[r["set"].replace(" new", "")] = r
    doms = [d for d in NAMES if any(k[0] == d for k in runs)]
    modes = [m for m in ("whole", "operators") if any(k[1] == m for k in runs)]
    size = 1.75 * len(doms), 2.1 * len(modes) + .5
    fig, axes = plt.subplots(len(modes), len(doms), figsize=size, sharex=True,
                             sharey=True, squeeze=False, layout="constrained")
    for row, mode in zip(axes, modes, strict=True):
        for ax, dom in zip(row, doms, strict=True):
            sets = runs.get((dom, mode), {})
            order = [t for t in ("three", "four", "ten", "large room", "3 enemies",
                                 *SIZES.get(dom, "").split()) if t in sets]
            for t, (color, line, mark) in zip(order, SHADES, strict=False):
                r = sets[t]
                y = [s[0] for s in r["success"]]
                ax.plot(np.array(r["steps"]) / 1e6, y, line, marker=mark, ms=3.5, lw=1.5,
                        color=color, label=LABEL.get(t, t), clip_on=False)
                print(dom, mode, t, r["steps"][-1], y)
            if order:
                ax.legend(loc="lower center", bbox_to_anchor=(.5, .98), handlelength=2.2,
                          labelspacing=.2, borderaxespad=0)
            else:
                ax.text(.5, .5, "not run yet", transform=ax.transAxes, ha="center", fontsize=8,
                        color="#6B6B6B")
            ax.set(xlim=(0, 1.01), ylim=(0, 1.02), xticks=(0, .5, 1), xticklabels=("0", "0.5", "1"))
        row[0].set_ylabel(f"{LEARNERS[mode][0]}\n" * (len(modes) > 1) + "Success rate")
    for ax, dom in zip(axes[0], doms, strict=True):
        ax.set_title(NAMES[dom], loc="left", pad=44)
    fig.supxlabel("Training steps on the test maps (millions)", fontsize=9)
    save(fig, out / "grl_few_shot_1m")


LABEL = {"three": "3 boxes", "four": "4 boxes", "ten": "2 boxes, 10x10", "large room": "Large room"}


def save(fig: plt.Figure, f: Path) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    for kind in ("png", "pdf"):
        fig.savefig(f.with_suffix(f".{kind}"))
    plt.close(fig)


if __name__ == "__main__":
    few_50k(Path(sys.argv[1]))
    if any((HERE / "few/through").glob("*new.json")):
        few_1m(Path(sys.argv[1]))
