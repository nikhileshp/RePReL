"""Zero-shot success against the training steps of a run, Ours next to greedy D2L with and
without slack (sample_llm, sample_stages, sample_d2l; final maps of Gold Miner and CraftWorld).

    GRID_SAMPLED=1 python -m reprel.scripts.plot_budgets OUTPUT_FOLDER

Every method learns from the same saved steps in each of the five runs (three stages: from its
own). Intervals: 95%, from resampling runs and maps. A point with a run
missing is left out and "not finished" in the table.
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
from reprel.rddl import same_validate_d2l as vd
from reprel.rddl import sample_d2l as d2
from reprel.rddl import sample_test as st
from reprel.scripts.plot_same_facts import EXACT, GREEDY, OURS, save, style

HOME = Path("results/studies/sample_efficiency")
STEPS = (100, 300, 1000, 3000)
METHODS = {"Ours": ("test", "fixed", OURS, "o", "-"),
           "Ours, three stages": ("test", "staged", OURS, "v", "--"),
           "D2L (greedy)": ("d2l/test", "d2l", GREEDY, "^", "-"),
           "D2L (greedy, slack)": ("d2l/test", "slack", EXACT, "s", "-")}


def sizes(dom: str, method: str, steps: int, runs: int = 5) -> list[np.ndarray]:
    """[run, map] success for every size, mean over the five seeds."""
    folder, key, *_ = METHODS[method]
    res = sv.read(HOME / folder / f"{dom}.json")
    sets = sorted({k.split("|")[1] for k in res})
    try:
        return [np.array([np.mean([res[f"{key}_{steps}k_run{n}|{t}|{s}"] for s in range(5)], 0)
                          for n in range(runs)]) for t in sets]
    except KeyError:
        return []


def variables() -> list[str]:
    """What every picked abstraction reads, for each operator, budget, method and run."""
    text = ["# State variables behind the training-steps figure", ""]
    for dom in ("goldminer", "craftworld"):
        for op in vd.ops(dom):
            for b in STEPS:
                text += [f"## {dom} `{op}`, {b}k steps", ""]
                for label, (_, m, *_) in METHODS.items():
                    for n in range(5):
                        if m in d2.METHODS:
                            f = d2.out(f"pick_{m}", dom, b * 1000, n)
                            if not f.exists():
                                continue
                            name = sv.read(f)["picked"][op]
                            fs = sv.read(d2.out("select", dom, b * 1000, n, op))[m][name][
                                "features"]
                            got = ", ".join(f"`{x}`" for x in fs)
                        else:
                            cid = st.picked(m, dom, b * 1000, n)[op]
                            c = st.candidate(m, dom, op, b * 1000, n, cid)
                            phi, psi = (", ".join(f"`{x['name']}`" for x in c[k])
                                        for k in ("phi", "psi"))
                            got = f"{phi}; for actions {psi}"
                        text.append(f"- {label}, run {n + 1}: {got}")
                text.append("")
    return text


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "axes.linewidth": .6, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "xtick.major.width": .6, "ytick.major.width": .6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.2))
    lines = ["| Domain | Steps | " + " | ".join(METHODS) + " |", "|---" * (len(METHODS) + 2) + "|"]
    every, diffs = [], []
    for ax, (dom, title) in zip(axes, (("goldminer", "Gold Miner"), ("craftworld", "CraftWorld")),
                                strict=True):
        got = {(m, b): sizes(dom, m, b) for m in METHODS for b in STEPS}
        got = {k: v for k, v in got.items() if v}
        val = {k: nf.both([v]) for k, v in got.items()}
        for i, (m, (_, _, color, mark, dash)) in enumerate(METHODS.items()):
            y = np.array([val.get((m, b), (np.nan,) * 3) for b in STEPS])
            x = np.arange(len(STEPS)) + .07 * (i - 1.5)
            ax.errorbar(x, y[:, 0], abs(y[:, 1:].T - y[:, 0]), color=color, marker=mark, ls=dash,
                        lw=1, ms=4, elinewidth=.9, label=m, clip_on=False,
                        mfc="white" if dash == "--" else color)
        for b in STEPS:
            name = f"{b}k" if b < 1000 else f"{b // 1000}M"
            lines.append(f"| {title} | {name} | " + " | ".join(
                "{:.2f} [{:.2f}, {:.2f}]".format(*val[m, b]) if (m, b) in val else "not finished"
                for m in METHODS) + " |")
            for m in (m for m in METHODS if (m, b) in got):
                runs = np.mean([x.mean(1) for x in got[m, b]], 0)
                every.append(f"| {title} | {name} | {m} | " + " ".join(f"{v:.2f}" for v in runs)
                             + " |")
            for m in (m for m in list(METHODS)[2:] if (m, b) in got):
                d = [x - y for x, y in zip(got["Ours", b], got[m, b], strict=True)]
                diffs.append(f"| {title} | {name} | Ours minus {m} | "
                             + "{:+.2f} [{:+.2f}, {:+.2f}]".format(*nf.both([d])) + " |")
        style(ax, ax is axes[0])
        ax.set_title(title, fontsize=8, pad=5)
        ax.set_xticks(range(len(STEPS)), ["100k", "300k", "1M", "3M"])
        ax.set_xlabel("Training steps", fontsize=8)
    hands, names = axes[0].get_legend_handles_labels()
    fig.legend(hands, names, loc="upper center", ncols=4, frameon=False, fontsize=8,
               bbox_to_anchor=(.5, 1), borderaxespad=.1, handletextpad=.4)
    fig.tight_layout(rect=(0, 0, 1, .9))
    save(fig, out, "training_steps")
    (out / "training_steps.md").write_text("\n".join(
        ["Whole task, zero-shot, final maps, normal step limit, five runs with five seeds each,"
         " mean and 95% interval.", "", *lines, "", "| Domain | Steps | Difference | |",
         "|---|---|---|---|", *diffs, "", "| Domain | Steps | Method | The five runs |",
         "|---|---|---|---|", *every, ""]))
    (out / "state_variables.md").write_text("\n".join(variables()))


if __name__ == "__main__":
    main()
