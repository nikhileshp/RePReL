"""One figure per domain from the saved results: zero-shot and few-shot success of every method.

    python -m reprel.scripts.plot_domains <output folder> [--pruned-prompt] [domain ...]

Writes a PDF for the paper and a PNG of the same figure, at the width of one column (two panels) or
of the page. Every panel is one test set, on the whole task or on one operator. The curves are
few-shot: at step 0 the agent may act in an abstract state that never occurred in training, so step
0 is not the zero-shot success, where such a state counts as a failure. The zero-shot success is in
``numbers.md``, with the values behind the figures.

Ours is the mean of five proposal runs, five seeds each; its error is over the five run means. The
other errors are over the five seeds. Per-operator results of MiniGrid, Dungeon World, CraftWorld
and Office are not drawn (exact Q*, old proposals), nor those of Taxi and Box World (one selected
candidate instead of five proposal runs).

With ``--pruned-prompt``, Ours comes from the proposal runs whose prompt shows the abstraction after
Refine and Prune (``results/studies/refine_prune``, selected by the smallest Q-value error among the
safe candidates). They exist only for the whole task of the six domains of ``PRUNED``.
"""

from __future__ import annotations

import csv
import functools
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("results")
# key, label, color, marker, line width
METHODS = (("ours", "Ours", "#D55E00", "o", 1.6),
           ("expert", "Expert-written", "#0072B2", "s", 1.0),
           ("refined", "PDDL with refinement", "#8A8A8A", "D", 1.0),
           ("d2l", "D2L", "#AA4499", "^", 1.0),
           ("grl", "GRL", "#009E73", "v", 1.0),
           ("none", "No abstraction", "#000000", "x", 1.0))
BEST_K = {"taxi": 12, "blocksworld": 5}  # 9 elsewhere; most success after few-shot
NO_EXPERT = ("minigrid", "dungeon", "goldminer", "blocksworld", "hanoi", "logistics")
PRUNED = {  # domain -> title and test sets, whole task only
    "craftworld": ("CraftWorld", {"8x8": "8×8", "10x10": "10×10"}),
    "minigrid": ("MiniGrid", {"3 extra keys": "3 extra keys", "16x16": "16×16"}),
    "dungeon": ("Dungeon World", {"large room": "Large room", "3 enemies": "3 enemies"}),
    "office": ("Office", {"new places": "New places", "6 items": "6 items"}),
    "goldminer": ("Gold Miner", {"6x6": "6×6", "8x8": "8×8"}),
    "blocksworld": ("Blocksworld", {f"blocks{n}": f"{n} blocks" for n in (6, 7, 10, 20)})}
LIMIT = "within the limit of {}"
TWICE = "within twice the fewest steps"


@dataclass
class Curve:
    steps: np.ndarray
    runs: np.ndarray  # independent repetitions x steps
    zero: float

    @property
    def mean(self) -> np.ndarray:
        return self.runs.mean(0)

    @property
    def error(self) -> np.ndarray:
        return self.runs.std(0, ddof=1) / np.sqrt(len(self.runs))


@dataclass
class Panel:
    title: str
    curves: dict[str, Curve] = field(default_factory=dict)


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def average(curves: list[Curve]) -> Curve:
    """Five proposal runs as five repetitions."""
    if len(curves) != 5:
        raise ValueError(f"{len(curves)} proposal runs instead of 5")
    return Curve(curves[0].steps, np.array([c.mean for c in curves]),
                 float(np.mean([c.zero for c in curves])))


def seeds(d: dict) -> np.ndarray:
    if len(d) != 5:
        raise ValueError(f"{len(d)} seeds instead of 5")
    return np.array([d[k] for k in sorted(d)], float)


def collect(domain: str, title: str, of: Callable[[str], Curve], ours: list[str]) -> Panel:
    p = Panel(title, {"ours": average([of(n) for n in ours])})
    for key, name in (("expert", "expert"), ("refined", "refined"),
                      ("d2l", f"d2l_maxsat_k{BEST_K.get(domain, 9)}"), ("grl", "grl"),
                      ("none", "none")):
        if key == "expert" and domain in NO_EXPERT:
            continue
        try:
            p.curves[key] = of(name)
        except (KeyError, FileNotFoundError):
            print(f"no saved curve: {domain}, {title}, {key}")
    return p


# ----------------------------------------------------------------------------- Taxi, Box World
def exact(domain: str, sets: dict[str, str]) -> list[Panel]:
    base = ROOT / domain / "runs/whole_task"
    rows = {(r["map"], r["method"]): r
            for r in csv.DictReader((ROOT / domain / "summary/whole_task.csv").open())}
    names = {"expert": "dfoci", "none": "none", "refined": "refined",
             "d2l_maxsat_k12": "maxsat_qual", "d2l_maxsat_k9": "maxsat_chg_k9"}
    out = []
    for s, title in sets.items():
        saved = load(base / "overall" / f"{s}{'_with' if domain == 'taxi' else ''}.json")

        def of(name: str, s: str = s, saved: dict = saved) -> Curve:
            if name.startswith("haiku"):
                d = load(base / "proposal_runs/3_rounds" / f"{s}__{name}_-_operators.json")
                return Curve(np.array(d["checkpoints"]), seeds(d["few-shot"]),
                             float(seeds(d["zero-shot"]).mean()))
            if name == "grl":
                files = [f for f in sorted(base.glob("overall/grl_*/grl_task_s*.json"))
                         if s in load(f)["runs"]]
                d = {f.stem: load(f) for f in files}
                note = rows[s, "GRL (no operators)"]["note"]
                return Curve(np.array(next(iter(d.values()))["checkpoints"]),
                             seeds({k: v["runs"][s]["transfer"]["success"] for k, v in d.items()}),
                             float(note.split("strict zero-shot ")[1].split(";")[0]))
            d = saved["methods"][f"{names[name]} / operators"]
            runs = d["success"]["warm"] if isinstance(d["success"], dict) else d["success"]
            return Curve(np.array(saved["checkpoints"]), np.array(runs, float),
                         d["zero_shot"]["success_random"])

        out.append(collect(domain, title, of, [f"haiku_{i}" for i in range(5)]))
    return out


# ----------------------------------------------------------- whole task of the other domains
def whole(domain: str, sets: dict[str, str], pruned: bool = False) -> list[Panel]:
    saved = load(ROOT / domain / "runs/whole_task" / f"{domain}.json")
    ours = "haiku"
    if pruned:
        new = load(ROOT / "studies/refine_prune/proposals/curves" / f"{domain}.json")
        if new["steps"] != saved["steps"]:
            raise ValueError(f"{domain}: the steps of the two files differ")
        saved["methods"] |= new["methods"]
        ours = "with"
    out = []
    for s, title in sets.items():
        def of(name: str, s: str = s) -> Curve:
            d = saved["methods"][name][s]
            return Curve(np.array(saved["steps"]), seeds(d["warm"]),
                         float(np.mean([z["done"] for z in d["zero"].values()])))
        out.append(collect(domain, title, of, [f"{ours}_{i}" for i in range(5)]))
    return out


# ------------------------------------------------------------------------------- one operator
def gold(op: str, s: str) -> Panel:
    base = ROOT / "goldminer/runs/few_shot"
    saved, grl = load(base / f"goldminer_{op}.json"), load(base / f"grl/goldminer_{op}.json")

    def of(name: str) -> Curve:
        steps = np.array(saved["steps"])
        if name == "grl":
            d = {k: v[s] for k, v in grl["seeds"].items()}
            return Curve(steps, seeds({k: v["warm"] for k, v in d.items()}),
                         float(np.mean([v["zero_shot"]["twice"] for v in d.values()])))
        d = saved["methods"][name]["test"][s]
        return Curve(steps, seeds(d["warm"]), d["zero_shot"]["twice"])
    title = f"{op}, {s.replace('x', '×')}"
    return collect("goldminer", title, of, [f"haiku_{i}" for i in range(5)])


def planning(domain: str, op: str, s: str, title: str) -> Panel:
    base = ROOT / domain / "runs/few_shot"
    saved, grl = load(base / f"{domain}_{op}.json"), load(base / f"grl/{domain}_{op}.json")

    def of(name: str) -> Curve:
        if name == "grl":
            d = {k: v[s] for k, v in grl["seeds"].items()}
            runs = seeds({k: v["warm"] for k, v in d.items()})[..., 1]
            return Curve(np.array(grl["steps"]), runs,
                         float(np.mean([v["zero_shot_starts"]["twice"] for v in d.values()])))
        d = saved["methods"][name][s]
        return Curve(np.array(saved["steps"]), seeds(d["warm"])[..., 1],
                     d["zero_shot_starts"]["twice"])
    return collect(domain, title, of, [f"haiku_named_{i}" for i in range(5)])


def domains() -> dict[str, tuple[str, str, int, Callable[[], list[Panel | None]]]]:
    """Name, title, measure of success, columns and panels (None: an empty place)."""
    return {
        "taxi": ("Taxi, whole task", LIMIT.format(
            "200 steps, or 300 with 3 passengers"), 5, lambda: exact("taxi", {
            "walls_new_2p": "4×4, new walls", "five_2p": "5×5", "six_open_2p": "6×6, open",
            "six_walls_2p": "6×6, walls", "four_open_3p": "4×4, 3 passengers"})),
        "boxworld": ("Box World, whole task", LIMIT.format(
            "200 steps, 100 more per extra box"), 4, lambda: exact("boxworld", {
            "new6": "6×6", "eight": "8×8", "ten": "10×10", "twelve": "12×12",
            "three": "3 boxes", "four": "4 boxes", "five": "5 boxes"})),
        "craftworld": ("CraftWorld, whole task", TWICE, 2, lambda: whole(
            "craftworld", {"8x8": "8×8", "10x10": "10×10"})),
        "minigrid": ("MiniGrid, whole task", TWICE, 2, lambda: whole(
            "minigrid", {"3 extra keys": "3 extra keys", "16x16": "16×16"})),
        "dungeon": ("Dungeon World, whole task", TWICE, 2, lambda: whole(
            "dungeon", {"large room": "Large room", "3 enemies": "3 enemies"})),
        "office": ("Office, whole task", TWICE, 2, lambda: whole(
            "office", {"new places": "New places", "6 items": "6 items"})),
        "goldminer": ("Gold Miner, whole task and each operator", TWICE, 4, lambda: [
            p for s in ("6x6", "8x8") for p in
            [*whole("goldminer", {s: f"Whole task, {s.replace('x', '×')}"}),
             *(gold(op, s) for op in ("get", "reach", "mine"))]]),
        "blocksworld": ("Blocksworld, whole task and each operator", TWICE, 4, lambda: [
            *whole("blocksworld", {
                f"blocks{n}": f"Whole task, {n} blocks" for n in (6, 7, 10, 20)}),
            planning("blocksworld", "clear", "blocks6", "clear, 6 blocks"),
            planning("blocksworld", "put_on", "blocks6", "put_on, 6 blocks")]),
        "hanoi": ("Hanoi, operator move_disk", TWICE, 2, lambda: [
            planning("hanoi", "move_disk", f"disks{n}", f"{n} disks") for n in (6, 7)]),
        "logistics": ("Logistics, whole task and each operator", TWICE, 4, lambda: [
            *whole("logistics", {"c4b3": "Whole task, 4 cities, 3 boxes",
                                 "c6b4": "Whole task, 6 cities, 4 boxes",
                                 "c10b8": "Whole task, 10 cities, 8 boxes"}), None,
            *(planning("logistics", op, s, f"{op}, {t}") for op in ("load", "deliver")
              for s, t in (("c4b3", "4 cities, 3 boxes"), ("c6b4", "6 cities, 4 boxes")))])}


# --------------------------------------------------------------------------------------- draw
def label(domain: str, key: str) -> str:
    text = next(m[1] for m in METHODS if m[0] == key)
    if key == "d2l":
        text += f" (K = {BEST_K.get(domain, 9)})"
    if key == "grl":
        text += " (K = 9)" + (", no operators" if domain in ("taxi", "boxworld") else "")
    return text


def place(cols: int, rows: int, legend: float) -> tuple[plt.Figure, plt.GridSpec, float, float]:
    """A figure of one column or of the page, with ``legend`` inches kept free at its top."""
    width = 3.3 if cols == 2 else 7.0
    height = 1.42 * rows + .2 + legend
    fig = plt.figure(figsize=(width, height))
    grid = fig.add_gridspec(rows, cols, left=.42 / width, right=1 - .1 / width,
                            top=1 - (.2 + legend) / height, bottom=.38 / height,
                            wspace=.14, hspace=.42)
    return fig, grid, width, height


def draw(domain: str, out: Path, pruned: bool = False) -> list[str]:
    if pruned:
        name, sets = PRUNED[domain]
        title, measure, cols = f"{name}, whole task", TWICE, len(sets)
        make = functools.partial(whole, domain, sets, pruned=True)
    else:
        title, measure, cols, make = domains()[domain]
    panels = make()
    rows = -(-len(panels) // cols)
    empty = [i for i in range(rows * cols) if i >= len(panels) or panels[i] is None]
    fig, grid, width, height = place(cols, rows, 0 if empty else .36 if cols == 2 else .2)
    table, handles = [], {}
    for i, p in enumerate(panels):
        if p is None:
            continue
        ax = fig.add_subplot(grid[i // cols, i % cols])
        for key, _, color, marker, lw in METHODS:
            c = p.curves.get(key)
            if c is None:
                continue
            z = 9 if key == "ours" else 3
            ax.fill_between(c.steps, c.mean - c.error, c.mean + c.error, color=color, alpha=.15,
                            lw=0)
            every = [int(np.flatnonzero(c.steps == s)[0]) for s in range(0, 50_001, 10_000)]
            handles[key], = ax.plot(c.steps, c.mean, color=color, lw=lw, marker=marker, ms=2.8,
                                    mew=.8, markevery=every, ls="--" if key == "none" else "-",
                                    zorder=z)
            table.append(f"| {p.title} | {label(domain, key)} | {c.zero:.2f} | {c.mean[0]:.2f} | "
                         f"{c.mean[c.steps == 10_000][0]:.2f} | {c.mean[-1]:.2f} ± "
                         f"{c.error[-1]:.2f} |")
        ax.set_ylim(-.04, 1.04)
        ax.set_yticks((0, .5, 1), ("0", "0.5", "1"))
        ax.set_xlim(-1_200, 51_200)
        ax.set_xticks((0, 25_000, 50_000), ("0", "25k", "50k"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(p.title, fontsize=8, pad=3)
        if i + cols >= len(panels):
            ax.set_xlabel("Steps", fontsize=8, labelpad=1)
        if i % cols:
            ax.tick_params(axis="y", labelleft=False)
        else:
            ax.set_ylabel("Success", fontsize=8, labelpad=2)
    keys = [m for m in METHODS if m[0] in handles]
    marks, names = [handles[m[0]] for m in keys], [m[1] for m in keys]
    if empty:
        first = grid[empty[0] // cols, empty[0] % cols].get_position(fig)
        last = grid[empty[-1] // cols, empty[-1] % cols].get_position(fig)
        fig.legend(marks, names, loc="center", ncols=1, frameon=False, fontsize=8,
                   bbox_to_anchor=((first.x0 + last.x1) / 2, (first.y0 + first.y1) / 2))
    else:
        fig.legend(marks, names, loc="upper center", ncols=3 if cols == 2 else 6, frameon=False,
                   fontsize=7.5 if cols == 2 else 8, bbox_to_anchor=(.5, 1),
                   borderaxespad=.1, columnspacing=1, handlelength=1.8, handletextpad=.5)
    fig.savefig(out / f"{domain}.pdf")
    fig.savefig(out / f"{domain}.png", dpi=400)
    plt.close(fig)
    return [f"## {title}", "", f"Success: done {measure}.", "",
            "| Test set | Method | Zero-shot | Step 0 | 10k steps | 50k steps |",
            "|---|---|---|---|---|---|", *table, ""]


def main() -> None:
    args = sys.argv[1:]
    pruned = "--pruned-prompt" in args
    out, *names = [a for a in args if a != "--pruned-prompt"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "axes.linewidth": .6, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "xtick.major.width": .6, "ytick.major.width": .6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    chosen = names or list(PRUNED if pruned else domains())
    text = ["Values behind the figures. Zero-shot: an abstract state that never occurred in "
            "training counts as a failure. Step 0: the agent may still act there. Ours: five "
            "proposal runs × five seeds, error over the run means; others: five seeds.", ""]
    if pruned:
        text[:0] = ["Ours: the runs whose prompt shows the abstraction after Refine and Prune.", ""]
    for d in chosen:
        text += draw(d, out, pruned)
    if not names:
        (out / "numbers.md").write_text("\n".join(text))


if __name__ == "__main__":
    main()
