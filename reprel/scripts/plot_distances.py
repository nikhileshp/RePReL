"""Zero-shot figure and table with both distances: "around" obstacles is the paper's main one
(filled marks), "through" them stands next to it (open marks).

    GRID_SAMPLED=1 python -m reprel.scripts.plot_distances OUTPUT_FOLDER

Final maps, measure, intervals and "through" are those of ``plot_final``. With "around" the greedy
versions of D2L have five runs (results/studies/d2l_runs/around), one in Box World. Nothing is in
the way in Taxi, so its value holds for both. A part without a complete test is left out of the
figure and is "not run" in the table.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from reprel.rddl import same_no_feedback as nf
from reprel.rddl import same_validate as sv
from reprel.scripts import plot_final as pf
from reprel.scripts.plot_same_facts import save, style

GREEDY = {"D2L (greedy)": ("d2l", pf.HELD / "d2l_around"),
          "D2L (greedy, slack)": ("slack", pf.HELD / "d2l_greedy_slack2_tol/around")}
OURS = nf.HOME / "around" / "test"  # written by the thread on larger maps
Got = tuple[dict, dict, list[str]]


def around(dom: str, label: str) -> Got:
    if dom == "taxi":
        return pf.METHODS[label][2](dom)
    if label == "Ours":
        f = OURS / f"{dom}.json"
        return sv.read(f), sv.read(f.with_name(f"{dom}_picks.json")), [
            f"feedback_{n}" for n in range(5)]
    if label not in GREEDY:
        return {}, {}, []
    m, home = GREEDY[label]
    if dom == "boxworld":
        res = sv.read(home / f"fresh_{dom}.json")
        names = {k.split("|")[0] for k in res}
        if len(names) > 1:
            raise ValueError(f"{label} {dom}: more than one pick")
        return res, dict.fromkeys(["pick"], *names) if names else {}, ["pick"]
    res = sv.read(pf.RUNS / "around" / f"test_{dom}.json")
    names = [f"{m}_run{n}" for n in range(5)]
    return res, {n: n for n in names}, names


VERSIONS = {"around": around, "through": lambda dom, label: pf.METHODS[label][2](dom)}


def sizes(dom: str, label: str, version: str) -> list[np.ndarray] | None:
    """[run, map] success for every size, or None while the test is not complete."""
    res, ids, names = VERSIONS[version](dom, label)
    if not res or not ids:
        return None
    try:
        got = nf.whole(res, ids, names, dom)
    except KeyError:
        return None
    return got if len(got) == len(pf.DOMAINS[dom][1]) else None


def draw(out: Path) -> list[str]:
    fig = plt.figure(figsize=(7, 3.3))
    grid = fig.add_gridspec(2, 12, left=.065, right=.99, top=.85, bottom=.11, wspace=1.1,
                            hspace=.62)
    place = [(0, 0, 3), (0, 3, 6), (0, 6, 9), (0, 9, 12), (1, 0, 3), (1, 3, 6), (1, 6, 12)]
    means, by_size, by_run = [], [], []
    for (dom, (title, names)), (row, a, b) in zip(pf.DOMAINS.items(), place, strict=True):
        ax = fig.add_subplot(grid[row, a:b])
        cells = []
        for j, (label, (color, marker, _)) in enumerate(pf.METHODS.items()):
            for v, version in enumerate(VERSIONS):
                got = sizes(dom, label, version)
                if got is None:
                    cells.append("not run")
                    continue
                cells.append("{:.2f} [{:.2f}, {:.2f}]".format(*nf.both([got])))
                by_run.append(f"| {title} | {label} | {version} | " + " ".join(
                    f"{x:.2f}" for x in np.mean([x.mean(1) for x in got], 0)) + " |")
                for i, (name, x) in enumerate(zip(names, got, strict=True)):
                    mean, lo, hi = nf.both([[x]])
                    by_size.append(
                        f"| {title} | {name.replace(chr(10), ' ')} | {label} | {version} | "
                        f"{mean:.2f} [{lo:.2f}, {hi:.2f}] | {x.shape[1]} |")
                    if dom == "taxi" and v:  # one value for both
                        continue
                    ax.errorbar(i + (j - 1.5) * .22 + (v - .5) * .09, mean,
                                [[max(mean - lo, 0)], [max(hi - mean, 0)]], fmt=marker,
                                color=color, mfc="white" if v else color, mew=.7,
                                elinewidth=.5 if v else .9, clip_on=False, zorder=3 - v,
                                ms=(3 if v else 3.6) + (.6 if marker in "o^" else 0))
        means.append(f"| {title} | " + " | ".join(cells) + " |")
        ax.set_title(title, fontsize=8, pad=5)
        ax.set_xlim(-.5, len(names) - .5)
        ax.set_xticks(range(len(names)), names)
        ax.tick_params(axis="x", length=0)
        style(ax, a == 0)
    dot = lambda color, marker, fill: Line2D(  # noqa: E731
        [], [], ls="", marker=marker, color=color, mfc=fill, ms=4.5, mew=.8)
    handles = [dot(c, m, c) for c, m, _ in pf.METHODS.values()]
    fig.legend([*handles, dot("#444444", "o", "#444444"), dot("#444444", "o", "white")],
               [*pf.METHODS, "around obstacles", "through obstacles"], loc="upper center", ncols=6,
               frameon=False, fontsize=7.5, bbox_to_anchor=(.5, 1), borderaxespad=.1,
               handletextpad=.2, columnspacing=1.2)
    save(fig, out, "zero_shot_both_distances")
    head = [f"{m}, {v}" for m in pf.METHODS for v in VERSIONS]
    return ["Success of the whole task on the final maps, zero-shot, within the step limit, with "
            "95% intervals.", "", "| Domain | " + " | ".join(head) + " |",
            "|" + "---|" * (len(head) + 1), *means, "",
            "| Domain | Size | Method | Distance | Success | Maps |", "|---|---|---|---|---|---|",
            *by_size, "", "| Domain | Method | Distance | Every run |", "|---|---|---|---|",
            *by_run]


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    pf.rc()
    (out / "numbers.md").write_text("\n".join(draw(out)) + "\n")


if __name__ == "__main__":
    main()
