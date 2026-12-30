"""Figures of the runs in which every method gets the same facts (results/studies/same_facts and
results/studies/validation), at paper size, as PDF and PNG.

    python -m reprel.scripts.plot_same_facts <output folder>

``zero_shot``: success without learning on new larger maps, one panel per domain, for the candidate
picked by validation (filled) and without it (open). ``few_shot_<domain>`` and
``few_shot_around_<domain>``: learning curves on the larger maps, with distances through and around
obstacles, for the pick without validation. Ours: five LLM runs x five seeds, error over the run
means. D2L: five seeds of one selection of features. "D2L" counts only optimal transitions as good;
"D2L with slack" also those on a plan of at most twice the fewest steps, and is a series of its own
in ``zero_shot``, in each domain whose test is complete. ``numbers.md``: the values. GRL is left out
until its rerun with the authors' code, and the other baselines until they are scored again.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SAME, HELD = Path("results/studies/same_facts"), Path("results/studies/validation")
OURS, GREEDY, EXACT, SLACK = "#D55E00", "#AA4499", "#0072B2", "#117733"
STEPS = np.arange(0, 50_001, 5_000)
GRIDS = ("goldminer", "craftworld", "minigrid", "dungeon", "office")
ZERO = {  # domain -> title and new test sets
    "goldminer": ("Gold Miner", {"8x8 new": "8×8", "10x10 new": "10×10", "12x12 new": "12×12"}),
    "craftworld": ("CraftWorld", {"10x10 new": "10×10", "12x12 new": "12×12",
                                  "14x14 new": "14×14"}),
    "minigrid": ("MiniGrid", {"12x12 new": "12×12", "16x16 new": "16×16", "20x20 new": "20×20"}),
    "dungeon": ("Dungeon World", {"large room new": "large\nroom", "3 enemies new": "3\nenemies"}),
    "office": ("Office", {"new places new": "new\nplaces", "6 items new": "6\nitems"}),
    "boxworld": ("Box World", {"three_new": "3\nboxes", "four_new": "4\nboxes",
                               "ten_new": "10×10"}),
    "taxi": ("Taxi", {"six_walls_2p": "6×6,\nwalls"})}
OPS = {  # domain -> operators, in the order of the picks
    "goldminer": ("get", "reach", "mine"),
    "craftworld": ("pick", "go_to"),
    "minigrid": ("pickup", "unlock", "reach"),
    "dungeon": ("attack_enemy", "get_key_in_door"),
    "office": ("pickup", "deliver"),
    "boxworld": ("pick_key", "unlock"),
    "taxi": ("pickup", "drop")}
FEW = {  # domain -> test sets
    "goldminer": {"6x6": "6×6", "8x8": "8×8"}, "craftworld": {"8x8": "8×8", "10x10": "10×10"},
    "minigrid": {"3 extra keys": "3 extra keys", "16x16": "16×16"},
    "dungeon": {"large room": "Large room", "3 enemies": "3 enemies"},
    "office": {"new places": "New places", "6 items": "6 items"},
    "boxworld": {"eight": "8×8", "ten": "10×10", "twelve": "12×12", "three": "3 boxes",
                 "four": "4 boxes", "five": "5 boxes"},
    "taxi": {"five_2p": "5×5", "six_open_2p": "6×6, open", "six_walls_2p": "6×6, walls",
             "four_open_3p": "4×4, 3 passengers"}}


def load(f: Path) -> dict:
    return json.loads(f.read_text())


def spread(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error over the first axis."""
    return x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x))


# ------------------------------------------------------------------------------------ zero-shot
def zero_ours(domain: str, test: str) -> dict[bool, np.ndarray]:
    """Validation or not -> one value per LLM run; a run without a working candidate counts 0."""
    grid = domain in GRIDS
    if grid:
        saved, sep = load(HELD / "test" / f"{domain}_zero.json"), f"|{test}|"
        picks = load(HELD / "test" / f"{domain}_zero_picks.json")
    else:
        saved, sep = load(HELD / "test" / f"{domain}_through_{test}.json"), "|"
        name = "boxworld_through_new" if domain == "boxworld" else "taxi_through"
        picks = {k: v["id"] for k, v in load(HELD / "test" / f"{name}_picks.json").items()}
    out = {}
    for held, rule in ((True, "held3" if grid else "held-safe"), (False, "now")):
        out[held] = np.array([
            np.mean([saved[f"{picks[f'{rule}_{n}']}{sep}{s}"]["done"] if grid else
                     saved[f"{picks[f'{rule}_{n}']}{sep}{s}"] for s in range(5)])
            if f"{rule}_{n}" in picks else 0. for n in range(5)])
    return out


def zero_d2l(domain: str, test: str) -> dict[bool, np.ndarray]:
    saved = load(HELD / "d2l" / f"test_{domain}.json")
    picks = load(HELD / "d2l" / f"picks_{domain}.json")
    test = test if domain == "taxi" else test.replace("_", " ")
    return {held: np.array([saved[f"{picks[rule]}|{test}|{s}"] for s in range(5)], float)
            for held, rule in ((True, "held"), (False, "greedy8"))}


def zero_slack(domain: str, test: str) -> dict[bool, np.ndarray] | None:
    """None until the domain's test is complete. Without validation: size 8, D2L's own policy."""
    folder = HELD / "d2l_slack2" / "through"
    if not (folder / f"test_{domain}.json").exists():
        return None
    saved, picks = (load(folder / f"{x}_{domain}.json") for x in ("test", "picks"))
    test = test if domain == "taxi" else test.replace("_", " ")
    keys = {held: [f"{picks[rule]}|{test}|{s}" for s in range(5)]
            for held, rule in ((True, "held"), (False, "paper"))}
    if any(k not in saved for ks in keys.values() for k in ks):
        return None
    return {held: np.array([saved[k] for k in ks], float) for held, ks in keys.items()}


def stopped(domain: str, held: bool) -> bool:
    """Whether the solver ran out of time on a selection that "D2L with slack" uses there."""
    folder = HELD / "d2l_slack2" / "through"
    names = load(folder / f"picks_{domain}.json")["held" if held else "paper"].split(",")
    return any(load(folder / f"{domain}_{op}.json")[n.removesuffix("+q")]["status"] != "OPTIMUM"
               for op, n in zip(OPS[domain], names, strict=True))


def draw_zero(out: Path) -> list[str]:
    methods = [("Ours", OURS, "o", zero_ours), ("D2L", GREEDY, "^", zero_d2l)]
    results = {(m[0], d, t): m[3](d, t) for d, (_, ts) in ZERO.items() for t in ts
               for m in (*methods, ("D2L with slack", SLACK, "D", zero_slack))}
    slack = any(results["D2L with slack", d, t] for d, (_, ts) in ZERO.items() for t in ts)
    if slack:
        methods.append(("D2L with slack", SLACK, "D", zero_slack))
    height, step = (3.35, .13) if slack else (3.15, .18)  # step: between a method's two marks
    fig = plt.figure(figsize=(7, height))
    grid = fig.add_gridspec(2, 12, left=.065, right=.99, top=1 - (.6 if slack else .44) / height,
                            bottom=.35 / height, wspace=1.1, hspace=.62)
    place = [(0, 0, 3), (0, 3, 6), (0, 6, 9), (0, 9, 12), (1, 0, 3), (1, 3, 6), (1, 6, 9)]
    table, handles = [], {}
    for (domain, (title, tests)), (row, a, b) in zip(ZERO.items(), place, strict=True):
        ax = fig.add_subplot(grid[row, a:b])
        for i, (test, name) in enumerate(tests.items()):
            for j, (label, color, marker, _) in enumerate(methods):
                got = results[label, domain, test]
                if got is None:
                    continue
                for held in (True, False):
                    mean, error = spread(got[held])
                    text = f"{label}, {'with' if held else 'without'} validation"
                    x = i + (2 * j + (not held) - len(methods) + .5) * step
                    handles[text] = ax.errorbar(
                        x, mean, error, fmt=marker, color=color, ms=3.6 if marker == "D" else 4.5,
                        mew=.9, elinewidth=.9, mfc=color if held else "white", clip_on=False,
                        zorder=3)
                    table.append(f"| {title} | {name.replace(chr(10), ' ')} | {text} | "
                                 f"{mean:.2f} ± {error:.2f} |")
        ax.set_title(title, fontsize=8, pad=5)
        ax.set_xlim(-.5, len(tests) - .5)
        ax.set_xticks(range(len(tests)), tests.values())
        ax.tick_params(axis="x", length=0)
        style(ax, a == 0)
    order = [f"{m[0]}, {held} validation" for m in methods for held in ("with", "without")]
    fig.legend([handles[t] for t in order], order, loc="upper center",
               ncols=3 if slack else 4, frameon=False,
               fontsize=8, bbox_to_anchor=(.5, 1), borderaxespad=.1, handletextpad=.3)
    save(fig, out, "zero_shot")
    names = ("Ours", "D2L", "D2L with slack")
    means = [f"| {title} | " + " | ".join(
        "not finished" if any(results[m, d, t] is None for t in ts) else
        f"{np.mean([results[m, d, t][held].mean() for t in ts]):.2f}"
        + (" *" if m == "D2L with slack" and stopped(d, held) else "")
        for m in names for held in (True, False)) + " |" for d, (title, ts) in ZERO.items()]
    return ["## Zero-shot, new larger maps, mean over the test sets", "",
            "| Domain | " + " | ".join(f"{m}, {held} validation" for m in names
                                       for held in ("with", "without")) + " |",
            "|---" * 7 + "|", *means, "",
            "\\* The solver reached its time limit for at least one operator: its features satisfy "
            "all rules but are not proven to be the cheapest.", "",
            "## Zero-shot, new larger maps, distances through obstacles", "",
            "| Domain | Test set | Method | Success |", "|---|---|---|---|", *table, ""]


# ------------------------------------------------------------------------------------- few-shot
def few(domain: str, version: str, test: str) -> dict[str, np.ndarray]:
    """Method -> repetitions x checkpoints."""
    folder = SAME / version / "score_final"
    grid = domain in GRIDS
    saved = load(folder / (f"{domain}.json" if grid else f"{domain}_{test}.json"))
    middle = f"|{test}|warm|" if grid else "|warm|"
    runs = defaultdict(dict)
    for key, x in saved.items():
        if middle in key:
            method, seed = key.split(middle)
            runs[method][int(seed)] = x
    curve = lambda m: np.array([runs[m][s] for s in range(5)], float)  # noqa: E731
    ours = [curve(f"llm_{n}").mean(0) if f"llm_{n}" in runs else np.zeros(len(STEPS))
            for n in range(5)]
    return {"Ours": np.array(ours), "D2L (greedy)": curve("greedy"),
            "D2L (MaxSAT)": curve("maxsat")}


def draw_few(domain: str, version: str, out: Path) -> list[str]:
    tests = FEW[domain]
    cols = {2: 2, 4: 4, 6: 3}[len(tests)]
    rows = len(tests) // cols
    width, height = (3.3 if cols == 2 else 7), 1.42 * rows + .42
    fig = plt.figure(figsize=(width, height))
    grid = fig.add_gridspec(rows, cols, left=.42 / width, right=1 - .1 / width,
                            top=1 - .42 / height, bottom=.38 / height, wspace=.14, hspace=.42)
    table, handles = [], {}
    looks = ((OURS, "o", 1.6), (GREEDY, "^", 1.), (EXACT, "s", 1.))
    for i, (test, name) in enumerate(tests.items()):
        ax = fig.add_subplot(grid[i // cols, i % cols])
        for (label, runs), (color, marker, lw) in zip(few(domain, version, test).items(), looks,
                                                      strict=True):
            mean, error = spread(runs)
            ax.fill_between(STEPS, mean - error, mean + error, color=color, alpha=.15, lw=0)
            handles[label], = ax.plot(STEPS, mean, color=color, lw=lw, marker=marker, ms=2.8,
                                      markevery=2, zorder=9 if label == "Ours" else 3)
            table.append(f"| {ZERO[domain][0]} | {name} | {label} | {mean[0]:.2f} | "
                         f"{mean[2]:.2f} | {mean[-1]:.2f} ± {error[-1]:.2f} |")
        ax.set_xlim(-1_200, 51_200)
        ax.set_xticks((0, 25_000, 50_000), ("0", "25k", "50k"))
        ax.set_title(name, fontsize=8, pad=3)
        if i + cols >= len(tests):
            ax.set_xlabel("Steps", fontsize=8, labelpad=1)
        style(ax, i % cols == 0)
    fig.legend(handles.values(), handles, loc="upper center", ncols=3, frameon=False,
               fontsize=7 if cols == 2 else 8, bbox_to_anchor=(.5, 1), borderaxespad=.1,
               columnspacing=.8, handlelength=1.6, handletextpad=.4)
    save(fig, out, f"few_shot_{domain}" if version == "through" else f"few_shot_around_{domain}")
    return table


# ---------------------------------------------------------------------------------------- shared
def style(ax: plt.Axes, first: bool) -> None:
    ax.set_ylim(-.04, 1.04)
    ax.set_yticks((0, .5, 1), ("0", "0.5", "1"))
    ax.spines[["top", "right"]].set_visible(False)
    if first:
        ax.set_ylabel("Success", fontsize=8, labelpad=2)
    else:
        ax.tick_params(axis="y", labelleft=False)


def save(fig: plt.Figure, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=400)
    plt.close(fig)


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "axes.linewidth": .6, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "xtick.major.width": .6, "ytick.major.width": .6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    text = ["Values behind the figures, mean ± standard error. Ours: five LLM runs x five seeds, "
            "error over the run means. D2L: five seeds of one selection of features, so its error "
            "does not cover the selection.", "", *draw_zero(out)]
    for version in ("through", "around"):
        text += [f"## Few-shot, distances {version} obstacles, pick without validation", "",
                 "| Domain | Test set | Method | Step 0 | 10k steps | 50k steps |",
                 "|---|---|---|---|---|---|"]
        for domain in FEW:
            if version == "through" or domain not in ("office", "taxi"):  # these have one version
                text += draw_few(domain, version, out)
        text.append("")
    (out / "numbers.md").write_text("\n".join(text))


if __name__ == "__main__":
    main()
