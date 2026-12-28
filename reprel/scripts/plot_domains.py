"""One figure per domain from the saved results: zero-shot and few-shot success of every method.

    python -m reprel.scripts.plot_domains <output folder> [domain ...]

Every panel is one test set, on the whole task or on one operator. The strip on its left is the
zero-shot success, where an abstract state that never occurred in training counts as a failure. The
curves are few-shot: at step 0 the agent may still act in such a state, so a curve can start above
its dot. Also writes ``numbers.md``, the values behind the figures.

Ours is the mean of five proposal runs, five seeds each; its error is over the five run means. The
other errors are over the five seeds. Per-operator results of MiniGrid, Dungeon World, CraftWorld
and Office are not drawn (exact Q*, old proposals), nor those of Taxi and Box World (one selected
candidate instead of five proposal runs).
"""

from __future__ import annotations

import csv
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
METHODS = (("ours", "Ours", "#D55E00", "o", 2.6),
           ("expert", "Expert-written", "#0072B2", "s", 1.5),
           ("refined", "PDDL with refinement", "#8A8A8A", "D", 1.5),
           ("d2l", "D2L", "#AA4499", "^", 1.5),
           ("grl", "GRL (K = 9)", "#009E73", "v", 1.5),
           ("none", "No abstraction", "#000000", "x", 1.5))
BEST_K = {"taxi": 12, "blocksworld": 5}  # 9 elsewhere; most success after few-shot
NO_EXPERT = ("minigrid", "dungeon", "goldminer", "blocksworld", "hanoi", "logistics")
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
def whole(domain: str, sets: dict[str, str]) -> list[Panel]:
    saved = load(ROOT / domain / "runs/whole_task" / f"{domain}.json")
    out = []
    for s, title in sets.items():
        def of(name: str, s: str = s) -> Curve:
            d = saved["methods"][name][s]
            return Curve(np.array(saved["steps"]), seeds(d["warm"]),
                         float(np.mean([z["done"] for z in d["zero"].values()])))
        out.append(collect(domain, title, of, [f"haiku_{i}" for i in range(5)]))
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
            "200 steps, or 300 with 3 passengers"), 3, lambda: exact("taxi", {
            "walls_new_2p": "4×4, new walls", "five_2p": "5×5", "six_open_2p": "6×6, open",
            "six_walls_2p": "6×6, walls", "four_open_3p": "4×4, 3 passengers"})),
        "boxworld": ("Box World, whole task", LIMIT.format(
            "200 steps, 100 more per extra box"), 4, lambda: exact("boxworld", {
            "new6": "6×6, new layouts", "eight": "8×8", "ten": "10×10", "twelve": "12×12",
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
        "blocksworld": ("Blocksworld, whole task and each operator", TWICE, 3, lambda: [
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
    if key == "grl" and domain in ("taxi", "boxworld"):
        text += ", no operators"
    return text


def draw(domain: str, out: Path) -> list[str]:
    title, measure, cols, make = domains()[domain]
    panels = make()
    rows = -(-len(panels) // cols)
    width, height = 3.5 * cols + .5, 2.75 * rows + 1.95
    fig = plt.figure(figsize=(width, height))
    grid = fig.add_gridspec(rows, cols, left=.68 / width, right=1 - .15 / width,
                            top=1 - 1.25 / height, bottom=1.2 / height, wspace=.16, hspace=.42)
    table, handles = [], {}
    for i, p in enumerate(panels):
        if p is None:
            continue
        inner = grid[i // cols, i % cols].subgridspec(1, 2, width_ratios=(1, 3.6), wspace=.05)
        zero, few = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
        for j, (key, _, color, marker, lw) in enumerate(METHODS):
            c = p.curves.get(key)
            if c is None:
                continue
            z = 9 if key == "ours" else 3
            zero.plot(j, c.zero, marker, color=color, ms=6.5, mew=1.6, clip_on=False, zorder=z)
            few.fill_between(c.steps, c.mean - c.error, c.mean + c.error, color=color, alpha=.15,
                             lw=0)
            every = [int(np.flatnonzero(c.steps == s)[0]) for s in range(5_000, 50_001,
                                                                         10_000)]
            handles[key], = few.plot(c.steps, c.mean, color=color, lw=lw, marker=marker, ms=4.5,
                                     markevery=every, ls="--" if key == "none" else "-", zorder=z)
            table.append(f"| {p.title} | {label(domain, key)} | {c.zero:.2f} | {c.mean[0]:.2f} | "
                         f"{c.mean[c.steps == 10_000][0]:.2f} | {c.mean[-1]:.2f} ± "
                         f"{c.error[-1]:.2f} |")
        for a in (zero, few):
            a.set_ylim(-.03, 1.03)
            a.set_yticks(np.arange(0, 1.01, .25))
            a.grid(axis="y", color="#E4E4E4", lw=.8)
            a.set_axisbelow(True)
            a.spines[["top", "right"]].set_visible(False)
        few.spines["left"].set_visible(False)
        few.tick_params(axis="y", left=False, labelleft=False)
        few.set_xlim(0, 50_800)
        few.set_xticks(range(0, 50_001, 10_000), [f"{s // 1000}k" if s else "0" for s in
                                                  range(0, 50_001, 10_000)])
        zero.set_xlim(-.8, len(METHODS) - .2)
        zero.set_xticks([])
        zero.set_facecolor("#F6F6F6")
        zero.set_xlabel("zero-shot", fontsize=9, labelpad=7)
        few.set_xlabel("steps on the new problems", fontsize=9)
        zero.set_title(p.title, loc="left", fontsize=11)
        if i % cols:
            zero.tick_params(axis="y", labelleft=False)
        else:
            zero.set_ylabel("success", fontsize=10)
    keys = [m[0] for m in METHODS if m[0] in handles]
    fig.legend([handles[k] for k in keys], [label(domain, k) for k in keys], loc="lower center",
               ncols=3, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, .04 / height))
    x = .15 / width
    fig.text(x, 1 - .14 / height, title, fontsize=13.5, va="top", weight="bold")
    fig.text(x, 1 - .44 / height, f"Success = done {measure}. 5 seeds; Ours: 5 LLM runs × "
             "5 seeds. Mean ± standard error.\nZero-shot: an abstract state not seen in training "
             "is a failure. In the curves the agent may act there.", fontsize=9, va="top",
             color="#444444", linespacing=1.35)
    fig.savefig(out / f"{domain}.png", dpi=200)
    plt.close(fig)
    return [f"## {title}", "", f"Success: done {measure}.", "",
            "| Test set | Method | Zero-shot | Step 0 | 10k steps | 50k steps |",
            "|---|---|---|---|---|---|", *table, ""]


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "xtick.labelsize": 9, "ytick.labelsize": 9})
    chosen = sys.argv[2:] or list(domains())
    text = ["Values behind the figures. Zero-shot: an abstract state that never occurred in "
            "training counts as a failure. Step 0: the agent may still act there. Ours: five "
            "proposal runs × five seeds, error over the run means; others: five seeds.", ""]
    for d in chosen:
        text += draw(d, out)
    if not sys.argv[2:]:
        (out / "numbers.md").write_text("\n".join(text))


if __name__ == "__main__":
    main()
