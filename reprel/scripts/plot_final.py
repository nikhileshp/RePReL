"""Zero-shot figure and table from the final test only (results/studies/no_feedback/FINAL_TEST.md:
final maps, one pick rule on validation maps, success of the whole task within the step limit).

    GRID_SAMPLED=1 python -m reprel.scripts.plot_final OUTPUT_FOLDER

A method whose test of a domain is not complete is left out there and "not finished" in the table.
Intervals: 95%, from resampling the runs and the maps of a size. Ours has five LLM runs. The greedy
versions of D2L have five runs on separate data where results/studies/d2l_runs is complete. Else a
version of D2L is one selection of features, and its interval covers the maps only. Five seeds each.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reprel.rddl import same_no_feedback as nf
from reprel.rddl import same_validate as sv
from reprel.scripts.plot_same_facts import EXACT, GREEDY, OURS, SLACK, save, style

HELD = Path("results/studies/validation")
RUNS = Path("results/studies/d2l_runs")
DOMAINS = {  # title, sizes
    "goldminer": ("Gold Miner", ("8×8", "10×10", "12×12")),
    "craftworld": ("CraftWorld", ("10×10", "12×12", "14×14")),
    "minigrid": ("MiniGrid", ("12×12", "16×16", "20×20")),
    "dungeon": ("Dungeon World", ("large\nroom", "3\nenemies")),
    "office": ("Office", ("15×12", "18×15", "21×18")),
    "boxworld": ("Box World", ("3\nboxes", "4\nboxes", "10×10")),
    "taxi": ("Taxi", ("8×8", "10×10", "12×12", "10×10\n8 places", "20×20\n4 pass."))}


def ours(dom: str) -> tuple[dict, dict, list[str]]:
    f = nf.HOME / "test" / f"{dom}.json"
    return sv.read(f), sv.read(f.with_name(f"{dom}_picks.json")), [
        f"feedback_{n}" for n in range(5)]


def d2l_runs(m: str, folder: str, dom: str) -> tuple[dict, dict, list[str]]:
    """The saved selection (run 0) with the four new runs, once all four are tested."""
    res, ids, names = d2l(folder, dom)
    more = sv.read(RUNS / f"test_{dom}.json")
    new = [f"{m}_run{n}" for n in range(1, 5)]
    if not res or not all(any(k.startswith(n + "|") for k in more) for n in new):
        return res, ids, names
    return res | more, ids | {n: n for n in new}, names + new


def d2l(folder: str, dom: str) -> tuple[dict, dict, list[str]]:
    if dom != "office" and folder == "d2l_slack2":
        folder = "d2l_slack2_k7"
    home = HELD / folder if folder == "d2l" else HELD / folder / "through"
    res = sv.read(home / f"fresh_{dom}.json")
    names = {k.split("|")[0] for k in res}
    if len(names) > 1:
        raise ValueError(f"{folder} {dom}: more than one pick")
    return res, dict.fromkeys(["pick"], *names) if names else {}, ["pick"]


METHODS = {"Ours": (OURS, "o", ours),
           "D2L (greedy)": (GREEDY, "^", lambda d: d2l_runs("d2l", "d2l", d)),
           "D2L (greedy, slack)": (EXACT, "s", lambda d: d2l_runs(
               "slack", "d2l_greedy_slack2_tol", d)),
           "D2L with slack": (SLACK, "D", lambda d: d2l("d2l_slack2", d))}


def sizes(dom: str, method: str, mark: str = "") -> list[np.ndarray] | None:
    """[run, map] success for every size, or None while the test is not complete."""
    res, ids, names = METHODS[method][2](dom)
    if not res or not ids:
        return None
    nf.MARK = mark
    try:
        got = nf.whole(res, ids, names, dom)
    except KeyError:
        return None
    finally:
        nf.MARK = ""
    if len(got) != len(DOMAINS[dom][1]):
        raise ValueError(f"{dom}: {len(got)} sizes")
    return got


def draw(out: Path) -> list[str]:
    fig = plt.figure(figsize=(7, 3.2))
    grid = fig.add_gridspec(2, 12, left=.065, right=.99, top=.86, bottom=.11, wspace=1.1,
                            hspace=.62)
    place = [(0, 0, 3), (0, 3, 6), (0, 6, 9), (0, 9, 12), (1, 0, 3), (1, 3, 6), (1, 6, 12)]
    handles, by_size, means, by_run = {}, [], [], []
    for (dom, (title, names)), (row, a, b) in zip(DOMAINS.items(), place, strict=True):
        ax = fig.add_subplot(grid[row, a:b])
        cells = []
        for j, (label, (color, marker, _)) in enumerate(METHODS.items()):
            got, twice = sizes(dom, label), sizes(dom, label, "|twice")
            if got is None:
                cells.append("not finished")
                continue
            second = "" if dom in ("boxworld", "taxi") else f" ({nf.middle(twice):.2f})"
            cells.append("{:.2f} [{:.2f}, {:.2f}]".format(*nf.both([got])) + second)
            by_run.append(f"| {title} | {label} | " + " ".join(
                f"{v:.2f}" for v in np.mean([x.mean(1) for x in got], 0)) + " |")
            for i, (name, x) in enumerate(zip(names, got, strict=True)):
                mean, lo, hi = nf.both([[x]])
                by_size.append(f"| {title} | {name.replace(chr(10), ' ')} | {label} | {mean:.2f} "
                               f"[{lo:.2f}, {hi:.2f}] | {x.shape[1]} |")
                handles[label] = ax.errorbar(
                    i + (j - 1.5) * .19, mean, [[max(mean - lo, 0)], [max(hi - mean, 0)]],
                    fmt=marker, color=color, mew=.9, elinewidth=.9, clip_on=False, zorder=3,
                    ms=3.8 if marker in "sD" else 4.5)
        means.append(f"| {title} | " + " | ".join(cells) + " |")
        ax.set_title(title, fontsize=8, pad=5)
        ax.set_xlim(-.5, len(names) - .5)
        ax.set_xticks(range(len(names)), names)
        ax.tick_params(axis="x", length=0)
        style(ax, a == 0)
    order = [m for m in METHODS if m in handles]
    fig.legend([handles[m] for m in order], order, loc="upper center", ncols=4, frameon=False,
               fontsize=8, bbox_to_anchor=(.5, 1), borderaxespad=.1, handletextpad=.3)
    save(fig, out, "zero_shot")
    return ["Success of the whole task on the final maps, zero-shot, within the step limit, with "
            "95% intervals. In brackets: within twice the plan's steps.", "",
            "| Domain | " + " | ".join(METHODS) + " |", "|" + "---|" * (len(METHODS) + 1), *means,
            "", "| Domain | Size | Method | Success | Maps |", "|---|---|---|---|---|", *by_size,
            "", "| Domain | Method | Every run (D2L: the first is the single selection) |",
            "|---|---|---|", *by_run]


def rc() -> None:
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "axes.linewidth": .6, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "xtick.major.width": .6, "ytick.major.width": .6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rc()
    (out / "numbers.md").write_text("\n".join(draw(out)) + "\n")


if __name__ == "__main__":
    main()
