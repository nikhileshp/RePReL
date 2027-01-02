"""python plot.py OUT [--folder few] [--version around] [--most 100000] [--groups 1]: GRL's
few-shot learning curves on the final maps. --most cuts the curves at that number of steps,
--groups keeps the first groups of maps. Office has one version of the facts. Lines are means over
the groups of maps, bands go from the lowest to the highest group.
The seeds, the measure and the maps belong in the caption."""

import argparse
import json
import re
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
NAMES = {"craftworld": "CraftWorld", "minigrid": "MiniGrid", "goldminer": "Gold Miner",
         "dungeon": "Dungeon World", "office": "Office", "boxworld": "Box World", "taxi": "Taxi"}
SIZES = {"craftworld": "10x10 12x12 14x14", "minigrid": "12x12 16x16 20x20",
         "goldminer": "8x8 10x10 12x12", "office": "15x12 18x15 21x18"}
SETS = {"dungeon": ("large room", "3 enemies"), **{d: tuple(s.split()) for d, s in SIZES.items()}}
MODES = {"operators": "Per operator", "whole": "Whole task"}
SHADES = (("#1F5FA8", "-", "o"), ("#C8511B", "--", "s"), ("#3A7D44", ":", "^"))
mpl.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300,
    "savefig.bbox": "tight"})


def load(folder: str, version: str, most: int, groups: int) -> dict:
    """(domain, learner, set) -> the runs, one per group of maps."""
    out: dict = {}
    for f in sorted(HERE.glob(f"{folder}/*/*_fresh.json")):
        dom, mode, seed = re.match(r"([a-z]+)_([a-z]+)_s(\d+)", f.name).groups()
        r = json.loads(f.read_text())
        r["steps"] = [x for x in r["steps"] if x <= most]
        if dom in SETS and int(seed) < groups and f.parent.name == (
                "through" if dom == "office" else version):
            out.setdefault((dom, mode, r["set"].replace(" fresh", "")), []).append(r)
    return out


def main(out: Path, folder: str, version: str, most: int, groups: int) -> None:
    got = load(folder, version, most, groups)
    doms = [d for d in NAMES if any(k[0] == d for k in got)]
    top = max(r["steps"][-1] for rs in got.values() for r in rs)
    unit, word = (1e6, "millions") if top >= 1e6 else (1e3, "thousands")
    fig, axes = plt.subplots(2, len(doms), figsize=(1.45 * len(doms) + .3, 4.0), sharex=True,
                             sharey=True, squeeze=False, layout="constrained")
    for row, (mode, label) in zip(axes, MODES.items(), strict=True):
        for ax, dom in zip(row, doms, strict=True):
            for t, (color, line, mark) in zip(SETS[dom], SHADES, strict=False):
                rs = got.get((dom, mode, t), [])
                # the key shows every size, also one whose runs are not finished
                ax.plot([], [], line, marker=mark, ms=3.5, lw=1.5, color=color,
                        label=t.capitalize())
                if not rs:
                    print("no runs", dom, mode, t)
                    continue
                n = min(len(r["steps"]) for r in rs)
                x = np.array(rs[0]["steps"][:n]) / unit
                y = np.array([[s[0] for s in r["success"][:n]] for r in rs])
                ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=.18, lw=0)
                ax.plot(x, y.mean(0), line, marker=mark, ms=3.5, lw=1.5, color=color, clip_on=False)
                print(dom, mode, t, "groups", len(rs), "steps", rs[0]["steps"][n - 1],
                      y.mean(0).round(2).tolist())
            ax.set(xlim=(0, top / unit * 1.02), ylim=(0, 1.02))
        row[0].set_ylabel(f"{label}\nSuccess rate")
    axes[0][0].xaxis.set_major_formatter(lambda v, _: f"{v:g}")
    for ax, dom in zip(axes[0], doms, strict=True):
        ax.set_title(NAMES[dom], loc="left", pad=44)
        ax.legend(loc="lower left", bbox_to_anchor=(-.05, .99), handlelength=2.2,
                  labelspacing=.2, borderaxespad=0)
    fig.supxlabel(f"Few-shot steps on the new maps ({word})", fontsize=9)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"grl_few_shot_{version}.{ext}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--folder", default="few")
    p.add_argument("--version", default="around")
    p.add_argument("--most", type=int, default=1_000_000)
    p.add_argument("--groups", type=int, default=4)
    main(**vars(p.parse_args()))
