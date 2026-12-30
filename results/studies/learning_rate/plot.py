"""python results/studies/learning_rate/plot.py OUT.png OUT.md COLORS: learning curves on the new
test maps (LLM, validation pick, normal step limit), and the features of the picked abstractions."""

import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

HOME = Path(__file__).parent
SAME = HOME.parent / "same_facts"
NAMES = {"minigrid": "MiniGrid", "dungeon": "Dungeon World", "craftworld": "CraftWorld",
         "goldminer": "Gold Miner", "boxworld": "Box World", "office": "Office", "taxi": "Taxi"}
LINES = ("LLM abstraction, values carried over", "LLM abstraction, from scratch",
         "No abstraction, from scratch")
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"


def curves(d: str) -> tuple[float, list[np.ndarray]]:
    """Zero-shot, and per line [LLM run or seed, checkpoint]."""
    two = d not in ("boxworld", "taxi")
    res = json.loads((HOME / "final" / f"{d}.json").read_text())
    picks = json.loads((HOME / "picks" / f"{d}.json").read_text())
    maps = sorted({k.split("|")[1] for k in res})
    value = lambda x: np.array(x, float)[..., 0] if two else np.array(x, float)  # noqa: E731

    def get(rate: str, start: str) -> np.ndarray:
        return np.array([np.mean([value(res[f"llm{n}:" + ",".join(picks[f"held_{n}"].values())
                                            + f"|{t}|{rate}|{start}|{s}"])
                                  for t in maps for s in range(5)], 0) for n in range(5)])
    ground = json.loads((HOME / "ground_final" / f"{d}.json").read_text())
    by_seed = [np.mean([value(x) for k, x in ground.items() if k.endswith(f"|{s}")], 0)
               for s in range(5)]
    return get("-", "zero").mean(), [get("shrink", "warm"), get("shrink", "scratch"),
                                     np.array(by_seed)]


def plot(out: str, colors: list[str]) -> None:
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "text.color": INK})
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2), sharex=True, sharey=True)
    x = np.arange(11) * 5
    for ax, d in zip(axes.flat, NAMES, strict=False):
        zero, got = curves(d)
        ax.axhline(zero, color=INK, lw=1.4, ls=(0, (4, 3)), zorder=4)
        for y, c in zip(got, colors, strict=True):
            ax.fill_between(x, y.min(0), y.max(0), color=c, alpha=.13, lw=0)
            ax.plot(x, y.mean(0), color=c, lw=2, zorder=3)
        ax.set_title(NAMES[d], loc="left", fontsize=11, fontweight="bold")
        ax.set_ylim(-.03, 1.05)
        ax.set_xlim(0, 50)
        ax.set_yticks([0, .5, 1])
        ax.set_xticks([0, 25, 50], ["0", "25k", "50k"])
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.tick_params(colors=SOFT, length=0, labelbottom=True)
        for s in ax.spines.values():
            s.set_visible(False)
    last = axes.flat[-1]
    last.axis("off")
    keys = [plt.Line2D([], [], color=INK, lw=1.4, ls=(0, (4, 3)))] + [
        plt.Line2D([], [], color=c, lw=2) for c in colors]
    last.legend(keys, ["Zero-shot (no learning)", *LINES], loc="center",
                frameon=False, fontsize=10, labelcolor=INK, handlelength=2.2, labelspacing=1)
    fig.supylabel("Success on the whole task", fontsize=10, color=SOFT)
    fig.supxlabel("Learning steps on the new, larger maps", fontsize=10, color=SOFT, y=.045)
    fig.text(.98, .008, "Lines: mean of 5 seeds (LLM: 5 runs x 5 seeds). Bands: lowest to highest "
             "LLM run (no abstraction: seed).", ha="right", fontsize=8, color=SOFT)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(out, dpi=200)


def features(out: str) -> None:
    lines = ["# Features of the picked LLM abstractions (validation pick, normal step limit)", "",
             "| Domain | Operator | Run | State features | Action features |",
             "|---|---|---|---|---|"]
    for d, name in NAMES.items():
        picks = json.loads((HOME / "picks" / f"{d}.json").read_text())
        folder = SAME / ("proposals_v3" if d == "dungeon" else "proposals_v2") / d
        for n in range(5):
            for op, c in picks[f"held_{n}"].items():
                r, k = c[1:].split("c")
                f, = (folder / op / "through" / f"run{n}" / f"r{r}").glob("answer_*.json")
                cand = json.loads(f.read_text())["candidates"][int(k)]
                show = lambda p, cand=cand: ", ".join(x["name"] for x in cand[p])  # noqa: E731
                lines.append(f"| {name} | {op} | {n + 1} | {show('phi')} | {show('psi')} |")
    Path(out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    plot(sys.argv[1], sys.argv[3].split(","))
    features(sys.argv[2])
