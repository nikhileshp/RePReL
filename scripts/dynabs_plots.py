"""Figures of Experiment 1, drawn from stored records only (no run, no LLM call).

Figures B to I are in ``scripts/dynabs_plots_figs.py``: B start DBN against final DBN,
C detected / visited only / never visited, D detected pairs against training steps,
E share of seeds that detected each violating pair, F success against steps per
abstraction, G table size against final return, H the edges taken away in condition 1e,
I kinds of ground state mismatch per detected pair.

Figure A: one detected pair as two grids side by side. A detected pair is an
abstract-state-action pair for which the learner's log holds a ground state mismatch: two
ground states with the same abstract state whose results for the action differ. The
figure shows the abstract state, the action, both ground states and both results.

The two ground states are read from the stored rows of the run (``<out>/raw/<run>/``, not
in git). What was read is written to ``<out>/figs/A_detected_pair.json``; when the stored
rows are not there, the figure is drawn from that file instead.

Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_plots.py [--figure all|A|B|...|I] \
        [--run 1a_taxi_p2_3000] [--operator pickup] [--instance p1] \
        [--taxi 7,5] [--passenger 0,0] [--out results/dynabs/exp1]

Writes every figure as ``<out>/figs/<name>.png`` and ``.pdf`` and one caption line per
figure into ``<out>/figs/captions.md``. A figure whose records are missing is skipped
with a line in the log. The run log goes to ``<out>/logs``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

# Draw into files; no window is opened.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from dynabs_plots_figs import FIGURES, style  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from reprel.core.atoms import Obj  # noqa: E402
from reprel.core.state import State  # noqa: E402
from reprel.data_driven.stored import load_rows  # noqa: E402
from reprel.domains.taxi_layouts import LAYOUTS  # noqa: E402
from reprel.dynabs.render import (  # noqa: E402
    DEPOT_SHADES,
    FONT,
    PASSENGER_COLOURS,
    TAXI_COLOUR,
    cell_of,
    draw_taxi_state,
)
from reprel.dynabs.rows import view_of  # noqa: E402
from reprel.logging.runlog import note, run_log, traced  # noqa: E402

# The two variables that make up the abstract state of the pair in figure A.
TAXI_AT, PASSENGER_AT = "at(taxi,Location)", "at(P,Location)"
# Plain words for the stored ending of a step.
ENDINGS = {"fails": "the subtask fails", "continues": "the subtask goes on",
           "succeeds": "the subtask succeeds"}  # fmt: skip
NAME_A = "A_detected_pair"
# The Taxi layout of Experiment 1 (its README, section 1).
LAYOUT = "eight"
# What each subtask is, in plain words ({p} is the passenger of the subtask).
SUBTASKS = {"pickup": "pick up {p}", "drop": "deliver {p}"}
# The stored status names of a pair, in the words of the glossary.
STATUSES = {
    "unfixable in scope": "needs an other-object variable",
    "open (tie)": "undecided (several suspects)",
    "open (hidden)": "undecided (mixed)",
    "resolved": "fixed",
}


def location(cell: tuple[int, int]) -> str:
    """The location name of a (row, column) cell."""
    return f"l_{cell[0]}_{cell[1]}"


def plain(state: State) -> dict[str, Any]:
    """A ground state as plain data: every atom as text, every object with its type."""
    return {
        "atoms": state.to_strings(),
        "objects": sorted([o.name, o.type] for o in state.objects),
    }


def state_of(data: dict[str, Any]) -> State:
    """The ground state that ``plain`` wrote."""
    return State.from_strings(data["atoms"], [Obj(n, t) for n, t in data["objects"]])


def pick_steps(
    view: Any, operator: str, instance: str, wanted: tuple[Any, ...]
) -> list[tuple[float, str, Any]]:
    """Two stored steps of one abstract-state-action pair whose results differ.

    ``wanted`` is the abstract state as the values of (taxi cell, passenger cell). A log
    keeps one ground step per distinct (values, action, result): the first one seen. Among
    those kept for ``operator(instance)`` with the wanted abstract state and the action
    ``operator``, two are returned as (reward, ending, stored step) that differ in their
    result and agree on every variable about the operator's own objects, so only other
    objects differ. Steps of the same pair kept under another instance are not used.
    """
    table = view.table
    columns = list(table.columns)
    # Code of the abstract state of every row, and of the row's value on every variable.
    kept_codes, kept_keys = view.project([TAXI_AT, PASSENGER_AT])
    full_codes, _ = view.project(columns)
    if wanted not in kept_keys:
        raise ValueError(f"the log never has the abstract state {wanted}")
    state_code = kept_keys.index(wanted)
    action = list(table.actions).index(operator)
    # Per value on every variable: the first row of each result, for this instance only.
    by_full: dict[int, dict[tuple[float, str], int]] = {}
    rows = zip(kept_codes[view.now].tolist(), full_codes[view.now].tolist(),
               view.action.tolist(), strict=True)  # fmt: skip
    for i, (kept, full, act) in enumerate(rows):
        if kept != state_code or act != action or view.example(i).args != (instance,):
            continue
        by_full.setdefault(full, {}).setdefault((view.reward_of(i), view.done_of(i)), i)
    differing = [found for found in by_full.values() if len(found) > 1]
    if not differing:
        raise ValueError(
            f"no two stored steps of {operator}({instance}) in this pair differ in their result"
        )
    # A pair can have more than two results; the figure shows the first two.
    chosen = sorted(differing[0].items())[:2]
    return [(reward, ending, view.example(i)) for (reward, ending), i in chosen]


@traced
def find_pair(
    out: Path,
    run: str,
    operator: str,
    instance: str,
    taxi: tuple[int, int],
    passenger: tuple[int, int],
) -> dict[str, Any]:
    """Read the pair of figure A from the stored rows of a run, as plain data.

    The abstract state is "taxi at ``taxi``, the operator's passenger at ``passenger``".
    The rows are those of the run's last round, the log its stored pairs were found on.
    """
    record = json.loads((out / "runs" / f"{run}.json").read_text())
    last = record["rounds"][-1]
    label = f"round_{last['round']}"
    table, arrays, _ = load_rows(out / "raw" / run / f"{label}_{operator}")
    view = view_of(table, arrays, arrays["scope"], list(table.columns))
    wanted = (((location(taxi),),), ((location(passenger),),))
    picked = pick_steps(view, operator, instance, wanted)
    # Was the pair detected by the loop? Its name must be among the run's stored pairs.
    best = last["best"][operator]
    stored = {g["key"]: g for g in last["candidates"][operator][best]["ledger"]["groups"]}
    entry = stored.get(repr((wanted, operator)))
    steps = [
        {
            "reward": reward, "ending": ending, "episode": example.trajectory,
            "step": example.step, "before": plain(example.state),
            "after": plain(example.next_state),
        }
        for reward, ending, example in picked
    ]  # fmt: skip
    return {
        "run": run, "log": label, "operator": operator, "instance": instance,
        "layout": LAYOUT, "taxi": list(taxi), "passenger": list(passenger),
        "detected_by_the_loop": entry is not None,
        "status": STATUSES.get(entry["status"], entry["status"]) if entry else None,
        "steps": steps,
    }  # fmt: skip


def where(state: State, thing: str) -> str:
    """Where a thing is, in plain words."""
    for atom in state.atoms_with("in"):
        if atom.args[0] == thing:
            return "in the taxi"
    done = ", delivered" if any(a.args[0] == thing for a in state.atoms_with("delivered")) else ""
    for atom in state.atoms_with("at"):
        if atom.args[0] == thing:
            row, column = cell_of(atom.args[1])
            return f"at ({row},{column}){done}"
    return "nowhere"


def differing_passengers(first: State, second: State, instance: str) -> list[str]:
    """Other passengers about which the two ground states differ."""
    changed = first.atoms ^ second.atoms
    others = set(first.objects_of_type("passenger")) - {instance}
    return sorted(p for p in others if any(p in a.args for a in changed))


def describe(step: dict[str, Any], number: int, others: list[str]) -> str:
    """The lines under one grid: what differs, and the result of the action."""
    before, after = state_of(step["before"]), state_of(step["after"])
    lines = [f"Ground state {number}"]
    for other in others:
        target = next(a.args[1] for a in before.atoms_with("dest") if a.args[0] == other)
        row, column = cell_of(target)
        lines.append(f"{other} is {where(before, other)}, its destination is ({row},{column})")
    # What the action changed in the ground state.
    entered = sorted(a.args[0] for a in after.atoms_with("in") - before.atoms_with("in"))
    left = sorted(a.args[0] for a in after.atoms_with("delivered") - before.atoms_with("delivered"))
    changes = [f"{name} is picked up" for name in entered]
    changes += [f"{name} is delivered" for name in left]
    change = ", ".join(changes) if changes else "nothing changes"
    ending = ENDINGS.get(step["ending"], step["ending"])
    lines.append(f"Result: reward {step['reward']:g}, {ending}; {change}")
    return "\n".join(lines)


@traced
def figure_a(data: dict[str, Any], figs: Path) -> str:
    """Draw figure A from the stored pair and return its caption."""
    first, second = (state_of(step["before"]) for step in data["steps"])
    instance, operator = data["instance"], data["operator"]
    others = differing_passengers(first, second, instance)
    # The depots are not in a ground state; they come from the layout the run used.
    depots = LAYOUTS[data.get("layout", LAYOUT)].depots
    fig, axes = plt.subplots(1, 2, figsize=(19, 11.5))
    for number, (ax, step, state) in enumerate(
        zip(axes, data["steps"], (first, second), strict=True), 1
    ):
        draw_taxi_state(ax, state, marked=others, depots=depots)
        # The lines under the grid: what differs here and the result of the action.
        ax.text(
            0.5, -0.03, describe(step, number, others), transform=ax.transAxes,
            ha="center", va="top", fontsize=FONT + 2, linespacing=1.5,
        )  # fmt: skip
    taxi, passenger = tuple(data["taxi"]), tuple(data["passenger"])
    subtask = SUBTASKS.get(operator, operator + " for {p}").format(p=instance)
    fig.suptitle(
        f"Abstract state: taxi at ({taxi[0]},{taxi[1]}), {instance} at "
        f"({passenger[0]},{passenger[1]}).  Action: {operator}.  Subtask: {subtask}.\n"
        "Same abstract state and action, two ground states, two results.",
        fontsize=FONT + 4, y=0.985,
    )  # fmt: skip
    passengers = sorted(first.objects_of_type("passenger"))

    def ring(colour: str, filled: bool, edge: str, width: float, label: str) -> Line2D:
        """A circle for the key: filled for a passenger, dashed and empty for a destination."""
        return Line2D(
            [], [], linestyle="none", marker="o", markersize=18, label=label,
            markerfacecolor=colour if filled else "white", markeredgecolor=edge,
            markeredgewidth=width,
        )  # fmt: skip

    key: list[Any] = [Patch(facecolor=TAXI_COLOUR, edgecolor="black", label="taxi")]
    for i, name in enumerate(passengers):
        colour = PASSENGER_COLOURS[i % len(PASSENGER_COLOURS)]
        key.append(ring(colour, True, colour, 1.8, f"{name} is here"))
        key.append(ring(colour, False, colour, 1.8, f"destination of {name} (dashed in the grid)"))
    key.append(ring("white", False, "black", 3.0, "differs between the two ground states"))
    key.append(Line2D([0], [0], color="black", linewidth=4, label="wall"))
    for letter in sorted(depots):
        shade = DEPOT_SHADES.get(letter, "#E6E6E6")
        key.append(Patch(facecolor=shade, edgecolor="#B0B0B0", label=f"depot {letter}"))
    fig.legend(handles=key, loc="lower center", ncol=4, fontsize=FONT, frameon=False,
               columnspacing=2.5, handletextpad=0.8)  # fmt: skip
    fig.subplots_adjust(left=0.05, right=0.98, top=0.87, bottom=0.24, wspace=0.12)
    figs.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(figs / f"{NAME_A}.{suffix}", dpi=150)
    plt.close(fig)
    one, two = data["steps"]
    # Say "detected" only when the pair is among those the loop stored for this run.
    kind = "one detected pair" if data["detected_by_the_loop"] else (
        "one pair with a ground state mismatch in the log, not among the pairs the loop stored"
    )  # fmt: skip
    return (
        f"Figure A (`{NAME_A}`): {kind}. Taxi with "
        f"{len(passengers)} passengers, run {data['run']}; abstract state: taxi at "
        f"({taxi[0]},{taxi[1]}), {instance} at ({passenger[0]},{passenger[1]}); action: "
        f"{operator}. The two ground states differ only in {', '.join(others)}; the rewards "
        f"are {one['reward']:g} and {two['reward']:g}."
    )


def write_caption(figs: Path, name: str, caption: str) -> None:
    """Put the one-line caption of a figure into ``captions.md`` (replacing its old line)."""
    path = figs / "captions.md"
    kept = []
    if path.exists():
        kept = [line for line in path.read_text().splitlines() if f"`{name}`" not in line]
    lines = [line for line in kept if line.startswith("- ")] + [f"- {caption}"]
    head = "# Captions of the figures of Experiment 1\n\n"
    path.write_text(head + "\n".join(sorted(lines)) + "\n")


def draw_a(args: argparse.Namespace, out: Path, figs: Path) -> list[tuple[str, str]]:
    """Figure A: from the stored rows, or from the pair read from them earlier."""
    stored = figs / f"{NAME_A}.json"
    if (out / "raw" / args.run).exists():
        data = find_pair(out, args.run, args.operator, args.instance, args.taxi, args.passenger)
        figs.mkdir(parents=True, exist_ok=True)
        stored.write_text(json.dumps(data, indent=1))
    elif stored.exists():
        # The stored rows are not in git; the pair read from them earlier is.
        note(f"no stored rows of {args.run}; drawing from {stored}")
        data = json.loads(stored.read_text())
    else:
        raise FileNotFoundError(f"neither the stored rows of {args.run} nor {stored} exist")
    return [(NAME_A, figure_a(data, figs))]


def cell(text: str) -> tuple[int, int]:
    """A "row,column" command-line value as a cell."""
    row, column = text.split(",")
    return int(row), int(column)


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and draw inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--figure", choices=["A", *FIGURES, "all"], default="all")
    parser.add_argument("--run", default="1a_taxi_p2_3000")
    parser.add_argument("--operator", default="pickup")
    parser.add_argument("--instance", default="p1", help="the passenger of the subtask")
    parser.add_argument("--taxi", type=cell, default=(7, 5), help="row,column of the taxi")
    parser.add_argument("--passenger", type=cell, default=(0, 0), help="row,column of it")
    parser.add_argument("--out", default="results/dynabs/exp1")
    args = parser.parse_args(argv)
    out = Path(args.out)
    figs = out / "figs"
    wanted = ["A", *FIGURES] if args.figure == "all" else [args.figure]
    with run_log("dynabs_plots", out, sys.argv[1:] if argv is None else argv):
        style()
        for letter in wanted:
            try:
                captions = draw_a(args, out, figs) if letter == "A" else FIGURES[letter](out, figs)
            except FileNotFoundError as missing:
                # One figure without its records must not stop the others.
                note(f"figure {letter} skipped: {missing}")
                continue
            for name, caption in captions:
                write_caption(figs, name, caption)
            note(f"figure {letter}: wrote {', '.join(name for name, _ in captions) or 'nothing'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
