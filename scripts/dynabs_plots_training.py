"""Figures F and G of Experiment 1: the learners trained on fixed abstractions.

Called by ``scripts/dynabs_plots.py`` through ``dynabs_plots_figs.FIGURES``. Both read
stored records only: the reference rows under ``reference/`` and the final training run
of every run record under ``runs/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

# Draw into files; no window is opened.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from dynabs_plots_style import (  # noqa: E402
    BLUE,
    GREEN,
    GREY,
    ORANGE,
    PURPLE,
    RED,
    SETTINGS,
    Captions,
    save,
)
from matplotlib.lines import Line2D  # noqa: E402

from reprel.dynabs.render import FONT  # noqa: E402
from reprel.logging.runlog import note, traced  # noqa: E402

# --- F and G: the learners trained on the abstractions -----------------------------------


# What the loop started from, per condition (1b, 1c and 1d start from the LLM's DBNs).
LOOP_KINDS = {
    "1a": "final abstraction of the loop",
    "1e": "final abstraction of the loop, one edge taken away at the start",
    "llm": "final abstraction of the loop, start from the LLM's DBNs",
}


def trained(out: Path) -> list[dict[str, Any]]:
    """Every stored training run on a fixed abstraction, as plain rows.

    The reference rows (hand-written D-FOCI abstraction, full state; Taxi) and the final
    training run of every run of 1a and 1e (the abstraction the loop ended with).
    """
    rows = []
    for path in sorted((out / "reference").glob("*.json")):
        ref = json.loads(path.read_text())
        kind = (
            "hand-written D-FOCI abstraction"
            if ref["abstraction"] == "dfoci"
            else "full ground state"
        )
        rows.append({"kind": kind, "setting": f"taxi_p{ref['passengers']}", **ref})
    for path in sorted((out / "runs").glob("*.json")):
        record = json.loads(path.read_text())
        setting = (
            f"taxi_p{record['passengers']}" if record["domain"] == "taxi" else record["domain"]
        )
        kind = LOOP_KINDS.get(record["condition"], LOOP_KINDS["llm"])
        rows.append({"kind": kind, "setting": setting, "seed": record["seed"],
                     **record["final_training"]})  # fmt: skip
    return rows


HAND_WRITTEN, FULL_STATE = "hand-written D-FOCI abstraction", "full ground state"
# Panels of figure F that say nothing about the abstraction, with the note drawn on them.
NOT_INFORMATIVE = {"switches": "not informative:\naction problem"}
KIND_STYLE: dict[str, tuple[str, Any, str]] = {
    HAND_WRITTEN: (BLUE, "-", "o"),
    FULL_STATE: (RED, "-", "s"),
    LOOP_KINDS["1a"]: (GREEN, "--", "^"),
    LOOP_KINDS["llm"]: (ORANGE, "-.", "v"),
    LOOP_KINDS["1e"]: (PURPLE, ":", "x"),
}


@traced
def figure_f(out: Path, figs: Path) -> Captions:
    """Success against steps per abstraction: mean line and smallest-to-largest band over seeds."""
    rows = [r for r in trained(out) if "taken away" not in r["kind"]]
    settings = [s for s in SETTINGS if any(r["setting"] == s for r in rows)]
    if not settings:
        note("figure F: no stored training run")
        return []
    fig, axes = plt.subplots(1, len(settings), figsize=(6.2 * len(settings), 6), squeeze=False)
    example = ""
    last: dict[tuple[str, str], float] = {}
    for ax, setting in zip(axes[0], settings, strict=True):
        means: dict[str, np.ndarray] = {}
        for kind, (colour, line, _) in KIND_STYLE.items():
            chosen = [
                r["evaluations"] for r in rows if (r["setting"], r["kind"]) == (setting, kind)
            ]
            if not chosen:
                continue
            # Evaluations fall at slightly different steps per seed: align by their order.
            n = min(len(e) for e in chosen)
            steps = np.mean([[e[i]["steps"] for i in range(n)] for e in chosen], axis=0)
            success = np.array([[e[i]["success"] for i in range(n)] for e in chosen])
            means[kind] = success.mean(axis=0)
            last[(setting, kind)] = float(means[kind][-1])
            ax.plot(
                steps, success.mean(axis=0), color=colour, linestyle=line, linewidth=2.5, label=kind
            )
            ax.fill_between(
                steps, success.min(axis=0), success.max(axis=0), color=colour, alpha=0.15
            )
            if not example and kind.startswith("hand"):
                example = (
                    f"{SETTINGS[setting]}, {kind}: mean success {success.mean(axis=0)[-1]:.2f} at "
                    f"the last evaluation (step {int(steps[-1]):,}), {len(chosen)} seeds"
                )
        hand, loop = means.get(HAND_WRITTEN), means.get(LOOP_KINDS["1a"])
        said = ""
        if hand is not None and loop is not None and np.array_equal(hand, loop):
            # The two lines lie on each other: say so on the panel.
            said = (
                "loop = hand-written D-FOCI:\nidentical by construction\n(the loop changed no edge)"
            )
        elif setting in NOT_INFORMATIVE:
            said = NOT_INFORMATIVE[setting]
        if said:
            ax.text(0.04, 0.95, said, transform=ax.transAxes, ha="left", va="top", fontsize=FONT,
                    bbox={"facecolor": "white", "edgecolor": GREY, "pad": 5})  # fmt: skip
        ax.set_title(SETTINGS[setting])
        ax.set_xlabel("training steps")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, alpha=0.3)
    axes[0][0].set_ylabel("success rate of the greedy evaluation")
    key = [Line2D([0], [0], color=c, linestyle=s, linewidth=2.5, label=k)
           for k, (c, s, _) in KIND_STYLE.items() if any(r["kind"] == k for r in rows)]  # fmt: skip
    fig.legend(handles=key, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.1))
    taxi = [s for s in settings if s.startswith("taxi")]
    if taxi:
        good = [last.get((s, HAND_WRITTEN), float("nan")) for s in taxi]
        full = [last.get((s, FULL_STATE), float("nan")) for s in taxi]
        fig.suptitle(
            "Taxi: the D-FOCI abstraction ends at success "
            + ", ".join(f"{g:.2f}" for g in good)
            + "; the full ground state at "
            + ", ".join(f"{f:.2f}" for f in full)
            + f" ({', '.join(SETTINGS[s][6:] for s in taxi)})",
            y=1.02,
        )
    save(fig, figs, "F_success_over_steps")
    return [(
        "F_success_over_steps",
        "Figure F (`F_success_over_steps`): success rate against training steps per abstraction, "
        f"mean over seeds with the band from the smallest to the largest. {example}. "
        "For Taxi the loop changed no edge, so its final abstraction is the hand-written one and "
        "the two lines lie on each other; the toy domains have no reference rows.",
    )]  # fmt: skip


@traced
def figure_g(out: Path, figs: Path) -> Captions:
    """Table size against final return, one point per stored training run (Taxi)."""
    rows = [r for r in trained(out) if r["setting"].startswith("taxi")]
    if not rows:
        note("figure G: no stored Taxi training run")
        return []
    fig, ax = plt.subplots(figsize=(12, 7.5))
    shapes = {"taxi_p1": "o", "taxi_p2": "s", "taxi_p3": "^"}
    for row in rows:
        colour = KIND_STYLE[row["kind"]][0]
        hollow = row["kind"].startswith("final")
        ax.scatter(
            sum(row["table_sizes"].values()), row["final_return"], marker=shapes[row["setting"]],
            s=150 if hollow else 60, facecolors="none" if hollow else colour, edgecolors=colour,
            linewidths=1.8, alpha=0.8,
        )  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlabel("abstract states in the learner's tables at the end (sum over the subtasks)")
    ax.set_ylabel("final greedy return")
    ax.grid(True, alpha=0.3)
    key: list[Any] = [
        Line2D([], [], linestyle="none", marker="o", markersize=11, markeredgecolor=c,
               markerfacecolor="none" if k.startswith("final") else c, label=k)
        for k, (c, _, _) in KIND_STYLE.items() if any(r["kind"] == k for r in rows)
    ]  # fmt: skip
    key += [Line2D([], [], linestyle="none", marker=m, markersize=11, color="black",
                   label=SETTINGS[s])
            for s, m in shapes.items() if any(r["setting"] == s for r in rows)]  # fmt: skip
    ax.legend(handles=key, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    small = min(
        rows, key=lambda r: (sum(r["table_sizes"].values()), r["seed"] if "seed" in r else 0)
    )
    large = max(
        rows, key=lambda r: (sum(r["table_sizes"].values()), r["seed"] if "seed" in r else 0)
    )

    # Per setting: is the mean return of the hand-written abstraction above the full state's?
    def mean_return(setting: str, kind: str) -> float:
        """Mean final return of one abstraction in one setting (nan when it has no run)."""
        found = [r["final_return"] for r in rows if (r["setting"], r["kind"]) == (setting, kind)]
        return float(np.mean(found)) if found else float("nan")

    def sizes(kind: str) -> list[int]:
        """Table sizes of every run of one abstraction."""
        return [sum(r["table_sizes"].values()) for r in rows if r["kind"] == kind]

    settings = sorted({r["setting"] for r in rows})
    better = all(mean_return(s, HAND_WRITTEN) > mean_return(s, FULL_STATE) for s in settings)
    if better and sizes(HAND_WRITTEN) and sizes(FULL_STATE):
        ax.set_title(
            f"D-FOCI tables hold {min(sizes(HAND_WRITTEN)):,} to {max(sizes(HAND_WRITTEN)):,} "
            f"abstract states, full-ground-state tables {min(sizes(FULL_STATE)):,} to "
            f"{max(sizes(FULL_STATE)):,};\nthe mean return is higher with D-FOCI in each of the "
            f"{len(settings)} Taxi settings"
        )
    else:
        ax.set_title("Table size and final return, one point per training run")
    save(fig, figs, "G_table_size_return")
    return [(
        "G_table_size_return",
        "Figure G (`G_table_size_return`): abstract states in the learner's tables at the end "
        "against "
        "the final greedy return, one point per training run (Taxi). The size is the number of "
        "abstract states the learner met, not the number that exist. Example: the smallest "
        "tables hold "
        f"{sum(small['table_sizes'].values()):,} abstract states ({small['kind']}, "
        f"{SETTINGS[small['setting']]}, "
        f"return {small['final_return']:g}), the largest {sum(large['table_sizes'].values()):,} "
        f"({large['kind']}, {SETTINGS[large['setting']]}, return {large['final_return']:g}).",
    )]  # fmt: skip
