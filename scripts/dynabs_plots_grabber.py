"""Two extra figures of Experiment 1 about Grabber, from ``grabber_long.json``.

``scripts/dynabs_grabber_long.py`` writes that file (rounds of 100,000 steps, and the
results the simulator check has for one violating pair that no run detected). Called by
``scripts/dynabs_plots_figs.py`` as parts of figures D and E.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib

# Draw into files; no window is opened.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from dynabs_plots_style import BLUE, GREY, ORANGE, RED, Captions, save  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from reprel.dynabs.render import FONT  # noqa: E402
from reprel.logging.runlog import note, traced  # noqa: E402
from tests.synthetic_domains import BIN, POSITIONS  # noqa: E402

# File of the long rounds, relative to the result folder.
LONG = "grabber_long.json"
# Colours of the two items.
ITEM_COLOURS = {"i1": BLUE, "i2": ORANGE}


def load_long(out: Path) -> dict[str, Any] | None:
    """The stored long rounds, or None when the file is not there."""
    path = out / LONG
    if not path.exists():
        note(f"{path} is not there: the Grabber figures of 100,000 steps are skipped")
        return None
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def last_gain(curve: dict[str, Any]) -> int:
    """The first checkpoint at which a run had its final number of detected pairs."""
    final = curve["detected"][-1]
    return int(
        next(t for t, d in zip(curve["steps"], curve["detected"], strict=True) if d == final)
    )


@traced
def figure_d_long(out: Path, figs: Path) -> Captions:
    """Detected pairs against steps for Grabber rounds of 100,000 steps, one line per seed."""
    data = load_long(out)
    if data is None:
        return []
    runs = data["runs"]
    total = len(data["violating_pairs"])
    fig, ax = plt.subplots(figsize=(12, 6.5))
    for seed, curve in sorted(runs.items()):
        ax.step(
            curve["steps"], curve["detected"], where="post", linewidth=1.8, label=f"seed {seed}"
        )
    ends = sorted(curve["detected"][-1] for curve in runs.values())
    settled = max(last_gain(curve) for curve in runs.values())
    solved = max(
        next((s for s, rate in curve["success"] if rate >= 1.0), data["steps"])
        for curve in runs.values()
    )
    ax.axhline(total, color=GREY, linestyle=":", linewidth=1.5)
    ax.text(data["steps"], total + 0.15, f"all {total} violating pairs", ha="right", color=GREY)
    ax.set_ylim(0, total + 1.2)
    ax.set_xlabel("training steps of the round")
    ax.set_ylabel("detected pairs")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", ncol=2, frameon=False)
    span = f"{ends[0]}" if ends[0] == ends[-1] else f"{ends[0]} to {ends[-1]}"
    fig.suptitle(
        f"Grabber, get, rounds of {data['steps']:,} steps: detection stops at {span} of {total} "
        f"violating pairs\n(no new pair after step {settled:,} in any of {len(runs)} seeds)"
    )
    save(fig, figs, "D_grabber_long_round")
    # Rows of the pairs no run detected: visited often, always with one result.
    never = missed_everywhere(data)
    rows = [c["rows_per_violating_pair"][n] for c in runs.values() for n in never]
    seen = f"each visited {min(rows):,} to {max(rows):,} times per run" if rows else ""
    return [(
        "D_grabber_long_round",
        "Figure D, long round (`D_grabber_long_round`): detected pairs of get in Grabber when a "
        f"fresh learner trains for {data['steps']:,} steps on the final abstraction, one line per "
        f"seed. Every seed ends at {span} of {total} violating pairs and finds no new pair after "
        f"step {settled:,}; the greedy evaluation is at success 1.0 from step {solved:,} at the "
        f"latest. The {len(never)} pairs that stay undetected are not rare: {seen}, always with "
        "one result.",
    )]  # fmt: skip


def missed_everywhere(data: dict[str, Any]) -> list[str]:
    """Violating pairs that no long run detected (from the detected pairs stored per run)."""
    found = {name for run in data["runs"].values() for name in run["detected_pairs"]}
    return [name for name in data["violating_pairs"] if name not in found]


def draw_line(ax: Axes, atoms: list[str], subtask: str) -> None:
    """Draw one Grabber ground state: five positions in a row, the hand and the items."""
    where = dict(re.findall(r"at\((\w+),(\w+)\)", " ".join(atoms)))
    for k, position in enumerate(POSITIONS):
        ax.add_patch(Rectangle((k, 0), 1, 1, facecolor="#F4F4F4", edgecolor="black", linewidth=1.5))
        label = f"{position}\n(bin)" if position == BIN else position
        ax.text(k + 0.5, -0.12, label, ha="center", va="top", fontsize=FONT)
    items = sorted(name for name in where if name in ITEM_COLOURS)
    for name in items:
        k = POSITIONS.index(where[name])
        # Items on the same position sit side by side.
        same = [n for n in items if where[n] == where[name]]
        x = k + (same.index(name) + 1) / (len(same) + 1)
        wanted = name in subtask
        ax.scatter([x], [0.3], s=900, color=ITEM_COLOURS[name], zorder=3,
                   edgecolors="black", linewidths=3.5 if wanted else 0)  # fmt: skip
        ax.text(x, 0.3, name, ha="center", va="center", color="white", fontsize=FONT, zorder=4)
    k = POSITIONS.index(where["hand"])
    ax.annotate("hand", xy=(k + 0.5, 0.62), xytext=(k + 0.5, 1.35), ha="center", fontsize=FONT,
                arrowprops={"arrowstyle": "-|>", "linewidth": 2.5, "color": "black"})  # fmt: skip
    ax.set_xlim(-0.1, len(POSITIONS) + 0.1)
    ax.set_ylim(-0.75, 1.75)
    ax.set_aspect("equal")
    ax.axis("off")


@traced
def figure_e_diagonal(out: Path, figs: Path) -> Captions:
    """The results the simulator check has for one violating pair that no run detected."""
    data = load_long(out)
    if data is None or len(data["diagonal_results_in_simulator_check"]) < 2:
        return []
    results = sorted(data["diagonal_results_in_simulator_check"], key=lambda r: -r["reward"])[:2]
    fig, axes = plt.subplots(1, 2, figsize=(17, 4.6))
    for ax, result in zip(axes, results, strict=True):
        draw_line(ax, result["ground_state"], result["subtask"])
        colour = RED if result["ending"] == "fails" else "black"
        ax.set_title(
            f"Subtask {result['subtask']}, action grab\n"
            f"reward {result['reward']:g}, subtask {result['ending']}",
            color=colour,
        )
        ax.text(
            0.5, -0.02, f"{result['ground_states']} ground state(s) of the simulator check "
            "give this result", transform=ax.transAxes, ha="center", va="top", fontsize=FONT,
        )  # fmt: skip
    rows = [c["rows_per_violating_pair"][data["diagonal_pair"]] for c in data["runs"].values()]
    fig.suptitle(
        "Hand at the item's place: the second result needs i1 under the hand while the subtask "
        "is get(i2),\nand the plan always fetches i1 first, so the log never holds it",
        y=1.04,
    )
    fig.text(
        0.5, -0.05,
        "Abstract state: hand at x1, item of the subtask at x1, nothing held. Action: grab. "
        "The item of the subtask has a black edge.\ngrab takes the lowest-numbered item under "
        "the hand. For get(i2) that is i1 when both lie there, and the subtask fails.",
        ha="center", va="top", fontsize=FONT,
    )  # fmt: skip
    save(fig, figs, "E_grabber_same_place")
    good, bad = results
    return [(
        "E_grabber_same_place",
        "Figure E, same place (`E_grabber_same_place`): the two results the simulator check has "
        "for the violating pair with hand at x1 and item of the subtask at x1, action grab. With "
        f"the subtask {good['subtask']} the reward is {good['reward']:g} and the subtask "
        f"{good['ending']}; with {bad['subtask']} in the same ground state grab takes i1, the "
        f"reward is {bad['reward']:g} and the subtask {bad['ending']}. The plan fetches the items "
        "in the order of their numbers, so i1 is stored before get(i2) starts and the second "
        f"result never enters the log: {min(rows):,} to {max(rows):,} rows of this pair per run "
        f"of {data['steps']:,} steps, one result.",
    )]  # fmt: skip


__all__ = ["figure_d_long", "figure_e_diagonal"]
