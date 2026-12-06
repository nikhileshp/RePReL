"""Figures B to I of Experiment 1 (see ``scripts/dynabs_plots.py``, which calls these).

Everything is read from stored records: ``summary.json`` (one entry per run, written by
``scripts/dynabs_exp1_analyse.py``), the run records under ``runs/``, the reference rows
under ``reference/`` and the simulator check under ``keys/``. Only figure D reads the
stored rows (``raw/``, not in git); it keeps what it computed in a JSON file beside the
figure and draws from that file when the rows are not there.

Each ``figure_*`` function writes its PNG and PDF and returns (name, caption) pairs.
The words in the figures are those of the glossary of the README, not the code names.
"""

from __future__ import annotations

import ast
import functools
import json
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

# Draw into files; no window is opened.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from dynabs_plots_grabber import figure_d_long, figure_e_diagonal, load_long  # noqa: E402
from dynabs_plots_style import (  # noqa: E402
    ADDED_BY,
    BLUE,
    CHECKPOINT,
    EVIDENCE,
    GREY,
    KINDS,
    LAYOUT,
    NOT_KEPT,
    ORANGE,
    PAIR_AXIS,
    PLACES,
    RED,
    SETTINGS,
    TARGETS,
    Captions,
    save,
    style,
)
from dynabs_plots_training import figure_f, figure_g  # noqa: E402
from dynabs_problems import STEPS, make_problem  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from reprel.abstraction.dbn import make_dbn  # noqa: E402
from reprel.data_driven.coded_check import cell_conflicts  # noqa: E402
from reprel.data_driven.stored import load_rows  # noqa: E402
from reprel.domains.taxi_layouts import LAYOUTS  # noqa: E402
from reprel.dynabs.render import FONT  # noqa: E402
from reprel.dynabs.rows import view_of  # noqa: E402
from reprel.dynabs.unroll import unroll  # noqa: E402
from reprel.logging.runlog import note, traced  # noqa: E402

__all__ = ["FIGURES", "style"]


def load_summary(out: Path) -> list[dict[str, Any]]:
    """The per-run entries of ``summary.json``."""
    runs: list[dict[str, Any]] = json.loads((out / "summary.json").read_text())["runs"]
    return runs


def record_of(out: Path, run: str) -> dict[str, Any]:
    """The stored record of one run."""
    record: dict[str, Any] = json.loads((out / "runs" / f"{run}.json").read_text())
    return record


def violating_of(out: Path, setting: str, operator: str, kept: list[str]) -> dict[str, Any]:
    """The simulator check's entry for one kept set: its variable order and violating pairs."""
    path = out / "keys" / f"{setting}.json"
    if not path.exists():
        return {"kept": list(kept), "violating_groups": []}
    for entry in json.loads(path.read_text())["operators"].get(operator, {}).get("kept_sets", []):
        if set(entry["kept"]) == set(kept):
            found: dict[str, Any] = entry
            return found
    return {"kept": list(kept), "violating_groups": []}


def with_violating(runs: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Condition-1a runs per (setting, operator) that has violating pairs, in seed order.

    Figures C, D, E and I are about condition 1a (the start from the file's DBN). A run
    whose operator has no simulator check (the summary then holds a text, not counts) is
    left out, and so is a run that ended with other kept variables than the first run of
    its (setting, operator): its pairs have other names and cannot be counted with them.
    """
    found: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in sorted(runs, key=lambda r: (list(SETTINGS).index(r["setting"]), r["seed"])):
        if run["condition"] != "1a":
            continue
        for operator, entry in run["operators"].items():
            key = entry.get("answer_key")
            if not isinstance(key, dict) or not key["violating_groups"]:
                continue
            same = found.setdefault((run["setting"], operator), [])
            if same and set(same[0]["operators"][operator]["kept"]) != set(entry["kept"]):
                note(f"{run['run']}, {operator}: other kept variables, left out")
                continue
            same.append(run)
    return found


def title_of(setting: str, operator: str) -> str:
    """Plain title of one operator of one setting."""
    return f"{SETTINGS[setting]}: {operator}"


def place(value: str, setting: str) -> str:
    """A cell or position as text: a Taxi cell with its depot letter, else the name."""
    if not value.startswith("l_"):
        return value
    _, row, column = value.split("_")
    cell = (int(row), int(column))
    letters = {c: letter for letter, c in LAYOUTS[LAYOUT].depots.items()}
    return f"{letters.get(cell, '')} ({row},{column})".strip()


def parts_of(name: str) -> list[str]:
    """The value of every variable of a stored pair name that has one, in the name's order."""
    values, _ = ast.literal_eval(name)
    return [str(v[0][0]) for v in values if v]


# --- B: start DBN against final DBN ---------------------------------------------------


@functools.cache
def node_sets_of(domain: str, passengers: int | None) -> dict[str, Any]:
    """The node set of every operator of one setting (needed to read a stored DBN)."""
    return make_problem(domain, passengers or 1).node_sets()


def kept_of(record: dict[str, Any], operator: str, parents: dict[str, list[str]]) -> set[str]:
    """The kept variables of a stored DBN: what its reward and subtask end depend on."""
    nodes = node_sets_of(record["domain"], record["passengers"])[operator]
    return set(unroll(make_dbn(nodes, parents)))


def draw_dbn(
    ax: Axes,
    parents: dict[str, list[str]],
    marks: dict[tuple[str, str], Any],
    kept: set[str],
    words: dict[tuple[str, str], str],
) -> None:
    """Draw a DBN as two columns: the variables now (left) and what they decide (right).

    ``marks`` gives (colour, dashed) for the edges (parent, target) to set apart; every
    other edge is thin and grey. A marked edge that is not in ``parents`` is still drawn
    (an edge that is missing), and ``words`` puts a short label on an edge. A variable
    that is not in ``kept`` is written in grey: no check looks at its edges.
    """
    targets = [t for t in parents if t not in TARGETS] + [t for t in TARGETS if t in parents]
    left = ["action"] + [t for t in targets if t not in TARGETS]
    # A parent that has no next value of its own (a fixed fact such as a wall) goes last.
    named = sorted({p for ps in parents.values() for p in ps} | {p for p, _ in marks})
    left += [p for p in named if p not in left]
    rows = max(len(left), len(targets))
    y_left = {n: rows - 1 - i for i, n in enumerate(left)}
    y_right = {n: rows - 1 - i for i, n in enumerate(targets)}
    edges = {(p, t) for t, ps in parents.items() for p in ps} | set(marks)
    for parent, target in sorted(edges, key=lambda e: e in marks):
        colour, dashed = marks.get((parent, target), ("#C8C8C8", False))
        ax.plot(
            [0, 1], [y_left[parent], y_right[target]], color=colour,
            linewidth=3.2 if (parent, target) in marks else 1.3,
            linestyle="--" if dashed else "-", zorder=3 if (parent, target) in marks else 1,
        )  # fmt: skip
    for (parent, target), word in words.items():
        # The label sits on the edge, nearer to its target, on a white patch.
        y = 0.3 * y_left[parent] + 0.7 * y_right[target]
        ax.text(0.7, y, word, ha="center", va="center", fontsize=FONT, fontweight="bold",
                color=marks[parent, target][0], zorder=5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})  # fmt: skip

    def shade(name: str) -> str:
        """Black for a kept variable (and action, reward, subtask end), grey otherwise."""
        return "black" if name in kept or name in TARGETS or name == "action" else NOT_KEPT

    for name, y in y_left.items():
        ax.text(-0.04, y, name, ha="right", va="center", fontsize=FONT, color=shade(name))
    for name, y in y_right.items():
        label = TARGETS.get(name, f"next {name}")
        ax.text(1.04, y, label, ha="left", va="center", fontsize=FONT, color=shade(name))
    ax.scatter([0] * len(y_left), list(y_left.values()), s=40, zorder=4,
               color=[shade(n) for n in y_left])  # fmt: skip
    ax.scatter([1] * len(y_right), list(y_right.values()), s=40, zorder=4,
               color=[shade(n) for n in y_right])  # fmt: skip
    ax.set_xlim(-1.0, 2.1)
    ax.set_ylim(-0.6, rows - 0.4)
    ax.axis("off")


def changes_of(run: dict[str, Any], operator: str) -> set[tuple[str, str, str, str]]:
    """The edge changes of one run and operator as (action, parent, target, evidence)."""
    return {
        (e["action"], e["parent"], e["target"], e["basis"])
        for e in run["operators"][operator]["edges"]
    }


def dbn_figure(
    out: Path, figs: Path, runs: list[dict[str, Any]], run: dict[str, Any], operator: str, name: str
) -> tuple[str, str]:
    """One file: the start DBN and the final DBN of one operator of one run."""
    record = record_of(out, run["run"])
    start = record["rounds"][0]["candidates"][operator][0]["before"]["parents"]
    final = record["final"][operator]["dbn"]["parents"]
    changes = sorted(changes_of(run, operator))
    dropped = None
    if run["dropped_edge"] and run["dropped_edge"].split("|")[0] == operator:
        _, parent, target = run["dropped_edge"].split("|")
        dropped = (parent, target)
    # Start: the edge taken away is dashed. Final: every change in its evidence's colour,
    # and the edge taken away stays dashed when it did not come back.
    start_marks: dict[tuple[str, str], Any] = {dropped: (RED, True)} if dropped else {}
    start_words = {dropped: "taken away"} if dropped else {}
    final_marks: dict[tuple[str, str], Any] = {}
    final_words: dict[tuple[str, str], str] = {}
    for action, parent, target, basis in changes:
        final_marks[(parent, target)] = (EVIDENCE[basis][1], action == "remove")
    if dropped and dropped not in final_marks:
        # Not an edge of the final DBN: dashed and labelled, so it is not read as one.
        final_marks[dropped] = (RED, True)
        final_words[dropped] = "still missing"
    kept_start, kept_final = kept_of(record, operator, start), kept_of(record, operator, final)
    fig, axes = plt.subplots(1, 2, figsize=(17, 1.6 + 0.75 * (len(start) + 1)))
    draw_dbn(axes[0], start, start_marks, kept_start, start_words)
    draw_dbn(axes[1], final, final_marks, kept_final, final_words)
    axes[0].set_title(f"Start DBN (seed {run['seed']})")
    axes[1].set_title("Final DBN")
    used = sorted({basis for _, _, _, basis in changes}, key=list(EVIDENCE).index)
    key: list[Any] = [Line2D([0], [0], color="#C8C8C8", linewidth=1.3, label="edge, unchanged")]
    key += [
        Line2D([0], [0], color=EVIDENCE[b][1], linewidth=3.2,
               label=ADDED_BY.get(b, f"added: {EVIDENCE[b][0]}"))
        for b in used
    ]  # fmt: skip
    if dropped:
        word = "edge taken away before the run (not an edge of the DBN)"
        key.append(Line2D([0], [0], color=RED, linewidth=3.2, linestyle="--", label=word))
    word = "grey name: not a kept variable, so its edges are never checked"
    key.append(Line2D([], [], linestyle="none", marker="o", color=NOT_KEPT, label=word))
    fig.legend(handles=key, loc="lower center", ncol=1, frameon=False,
               bbox_to_anchor=(0.5, -0.02 - 0.05 * len(key)))  # fmt: skip
    setting = SETTINGS[run["setting"]]
    # How many runs of the same kind made exactly these changes.
    same_kind = [
        r for r in runs
        if (r["condition"], r["setting"], r["dropped_edge"])
        == (run["condition"], run["setting"], run["dropped_edge"])
    ]  # fmt: skip
    same = sum(changes_of(r, operator) == set(changes) for r in same_kind)
    added = sum(a != "remove" for a, _, _, _ in changes)
    alike = f"{same} of {len(same_kind)} seeds alike"
    if not dropped:
        takeaway = f"the loop added {added} edge(s) to the start DBN ({alike})"
    elif dropped in {(p, t) for _, p, t, _ in changes}:
        takeaway = f"the edge taken away came back ({alike})"
    elif dropped[1] not in kept_final and dropped[1] not in TARGETS:
        takeaway = (
            "the edge taken away is still missing: its target is not a kept variable, "
            f"so no check looks at it ({alike})"
        )
    else:
        why = run["restoration"]["exposure"]["class"]
        takeaway = f"the edge taken away is still missing ({why}; {alike})"
    fig.suptitle("\n".join(textwrap.wrap(f"{setting}, {operator}: {takeaway}", 95)))
    save(fig, figs, name)
    text = (
        f"{setting}, {operator}, seed {run['seed']}: start DBN and final DBN; {added} edge(s) added"
    )
    if dropped:
        back = "came back" if dropped in {(p, t) for _, p, t, _ in changes} else "did not come back"
        edge = f"{dropped[0]} -> {TARGETS.get(dropped[1], 'next ' + dropped[1])}"
        text += f"; the edge {edge} was taken away and {back}"
    return (
        name,
        f"Figure B (`{name}`): {text}. "
        f"Same changes in {same} of {len(same_kind)} runs of this kind.",
    )


@traced
def figure_b(out: Path, figs: Path) -> Captions:
    """Start DBN against final DBN: the operators whose DBN changed, and two runs of 1e."""
    runs = load_summary(out)
    captions: Captions = []
    first: dict[tuple[Any, ...], dict[str, Any]] = {}
    for run in sorted(runs, key=lambda r: r["seed"]):
        first.setdefault((run["condition"], run["setting"], run["dropped_edge"]), run)
    # Condition 1a: every operator of the lowest seed whose DBN changed.
    for (condition, setting, _), run in sorted(first.items(), key=lambda item: str(item[0])):
        if condition != "1a":
            continue
        for operator, entry in run["operators"].items():
            if entry["edges"]:
                name = f"B_dbn_{setting}_{operator}"
                captions.append(dbn_figure(out, figs, runs, run, operator, name))
    # Condition 1e: the first edge that came back and the first that did not.
    for restored, label in ((True, "restored"), (False, "never_exposed")):
        chosen = [
            r for key, r in sorted(first.items(), key=lambda item: str(item[0]))
            if key[0] == "1e" and r["restoration"]["restored"] is restored
        ]  # fmt: skip
        if chosen:
            operator = chosen[0]["dropped_edge"].split("|")[0]
            name = f"B_dbn_1e_{label}"
            captions.append(dbn_figure(out, figs, runs, chosen[0], operator, name))
    if not captions:
        note("figure B: no run changed an edge and there is no run of 1e")
    return captions


# --- C: detected / visited only / never visited ---------------------------------------


@traced
def figure_c(out: Path, figs: Path) -> Captions:
    """Stacked bars: shares of the violating pairs detected, only visited, never visited."""
    groups = with_violating(load_summary(out))
    if not groups:
        note("figure C: no setting has violating pairs")
        return []
    fig, ax = plt.subplots(figsize=(11, 7))
    labels, example, rows_known, unvisited = [], "", True, 0
    means: list[float] = []
    for x, ((setting, operator), runs) in enumerate(groups.items()):
        keys = [r["operators"][operator]["answer_key"] for r in runs]
        total = np.array([k["violating_groups"] for k in keys], dtype=float)
        detected = np.array([k["violating_groups_detected"] for k in keys]) / total
        # Without the stored rows the visited count is not known: count detected as visited.
        rows_known = rows_known and all(k["violating_groups_visited"] is not None for k in keys)
        seen = np.array([
            k["violating_groups_visited"] if k["violating_groups_visited"] is not None
            else k["violating_groups_detected"] for k in keys
        ]) / total  # fmt: skip
        parts = [detected.mean(), (seen - detected).mean(), (1 - seen).mean()]
        means.append(float(detected.mean()))
        unvisited += int(round(float(((1 - seen) * total).sum())))
        bottom = 0.0
        for share, colour in zip(parts, (BLUE, ORANGE, GREY), strict=True):
            ax.bar(x, share, bottom=bottom, color=colour, width=0.6, edgecolor="white")
            bottom += share
        # Smallest and largest detected share over the seeds.
        ax.errorbar(x, detected.mean(), yerr=[[detected.mean() - detected.min()],
                    [detected.max() - detected.mean()]],
                    color="black", capsize=8, linewidth=2)  # fmt: skip
        labels.append(
            f"{title_of(setting, operator)}\n{int(total[0])} violating pairs, {len(runs)} seeds"
        )
        if not example:
            example = (
                f"{title_of(setting, operator)}: detected share {detected.min():.2f} to "
                f"{detected.max():.2f} over {len(runs)} seeds (mean {detected.mean():.2f})"
            )
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("share of the violating pairs")
    ax.set_ylim(0, 1.02)
    key = [
        Patch(color=BLUE, label="detected (a ground state mismatch is in the log)"),
        Patch(color=ORANGE, label="visited only (in the log, one result only)"),
        Patch(color=GREY, label="never visited"),
        Line2D(
            [0],
            [0],
            color="black",
            linewidth=2,
            label="smallest to largest detected share over seeds",
        ),
    ]
    ax.legend(handles=key, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    misses = (
        "misses are pairs seen with one result only" if unvisited == 0
        else "misses are pairs seen with one result only or never visited"
    )  # fmt: skip
    ax.set_title(
        f"The log contained {min(means):.0%} to {max(means):.0%} of the violating pairs; {misses}"
    )
    save(fig, figs, "C_detected_visited")
    extra = (
        ""
        if rows_known
        else " The stored rows were not there, so visited is not known and is drawn as detected."
    )
    never = (
        "no pair was never visited" if unvisited == 0
        else f"{unvisited} pair(s), summed over runs, were never visited"
    )  # fmt: skip
    return [(
        "C_detected_visited",
        "Figure C (`C_detected_visited`): shares of the violating pairs that were detected, "
        "visited only, or never visited, mean over seeds with the smallest and largest "
        f"detected share. {example}. "
        f"Only operators with violating pairs are shown (condition 1a); {never}.{extra}",
    )]  # fmt: skip


# --- D: detected pairs against training steps -----------------------------------------


def detection_curve(
    view: Any, kept: list[str], operator: str, violating: list[str]
) -> dict[str, Any]:
    """Detected violating pairs after every ``CHECKPOINT`` steps of one stored log.

    A pair counts as detected at step t when the rows up to t hold two different results
    for it; with support one this is what the comparison on the first t steps would find.
    """
    found = cell_conflicts(view, kept, operator)["conflicts"]
    first = sorted(found[name]["first"] for name in violating if name in found)
    last = int(view.step.max()) if len(view.step) else 0
    steps = list(range(CHECKPOINT, last + CHECKPOINT, CHECKPOINT))
    return {
        "steps": steps,
        "detected": [int(np.searchsorted(first, t, side="right")) for t in steps],
        "violating": len(violating),
    }


def detection_curves(out: Path) -> dict[str, Any]:
    """The curve of every 1a run with violating pairs, from the stored rows."""
    curves: dict[str, Any] = {}
    for (setting, operator), runs in with_violating(load_summary(out)).items():
        entry = curves.setdefault(f"{setting}|{operator}", {})
        for run in runs:
            # The log of the last round is the one the run's stored pairs were found on.
            rounds = record_of(out, run["run"])["rounds"]
            last = max(r["round"] for r in rounds if r["candidates"].get(operator))
            label = f"round_{last}_{operator}"
            path = out / "raw" / run["run"] / label
            if not path.with_suffix(".npz").exists():
                raise FileNotFoundError(f"no stored rows at {path}")
            table, arrays, _ = load_rows(path)
            view = view_of(table, arrays, arrays["scope"], list(table.columns))
            check = violating_of(out, setting, operator, run["operators"][operator]["kept"])
            curve = detection_curve(view, check["kept"], operator, check["violating_groups"])
            stored = run["operators"][operator]["answer_key"]["violating_groups_detected"]
            curve["stored_detected"] = stored
            if curve["detected"] and curve["detected"][-1] != stored:
                note(f"figure D: {run['run']} ends at {curve['detected'][-1]}, stored {stored}")
            entry[str(run["seed"])] = curve
    return curves


@traced
def figure_d(out: Path, figs: Path) -> Captions:
    """Detected pairs / violating pairs against training steps, one line per seed."""
    cache = figs / "D_detection_over_steps.json"
    try:
        curves = detection_curves(out)
        figs.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(curves, indent=1))
    except FileNotFoundError as missing:
        if not cache.exists():
            note(f"figure D skipped: {missing}, and {cache} does not exist")
            return []
        note(f"figure D drawn from {cache}: {missing}")
        curves = json.loads(cache.read_text())
    if not curves:
        note("figure D: no setting has violating pairs")
        return []
    fig, axes = plt.subplots(1, len(curves), figsize=(8 * len(curves), 6.5), squeeze=False)
    example, differ = "", 0
    lengths: dict[str, int] = {}
    for ax, (name, by_seed) in zip(axes[0], curves.items(), strict=True):
        setting, operator = name.split("|")
        for seed, curve in sorted(by_seed.items()):
            share = np.array(curve["detected"]) / curve["violating"]
            ax.step(curve["steps"], share, where="post", linewidth=1.8, label=f"seed {seed}")
            differ += bool(curve["detected"]) and curve["detected"][-1] != curve["stored_detected"]
        ax.set_title(title_of(setting, operator))
        ax.set_xlabel("training steps of the round")
        ax.set_ylim(0, 1.03)
        family = SETTINGS[setting].split(",")[0]
        lengths[family] = STEPS[family.lower()]
        ax.grid(True, alpha=0.3)
        if not example:
            seed, curve = sorted(by_seed.items())[0]
            half = next((t for t, d in zip(curve["steps"], curve["detected"], strict=True)
                         if 2 * d >= curve["violating"]), None)  # fmt: skip
            example = (
                f"{title_of(setting, operator)}, seed {seed}: {curve['detected'][-1]} of "
                f"{curve['violating']} violating pairs detected at the end"
                + (f"; half of the violating pairs were detected by step {half:,}" if half else "")
            )
    axes[0][0].set_ylabel("detected pairs / violating pairs")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.12)
    )
    rounds = " and ".join(f"about {n:,} steps in {family}" for family, n in lengths.items())
    long_captions = figure_d_long(out, figs)
    # Did a Grabber seed detect more in the long round than in its round of the experiment?
    long = load_long(out) if long_captions else None
    short = curves.get("grabber|get", {})
    more = long is not None and any(
        long["runs"][seed]["detected"][-1] > curve["detected"][-1]
        for seed, curve in short.items() if seed in long["runs"] and curve["detected"]
    )  # fmt: skip
    fig.suptitle(
        f"Detected pairs over one round: a round is {rounds}"
        + (
            "\nGrabber's round ends before detection does (see D_grabber_long_round)"
            if more
            else ""
        ),
        y=1.04,
    )
    save(fig, figs, "D_detection_over_steps")
    check = (
        "The last point of every line equals the count stored with the run."
        if not differ else f"The last point differs from the stored count in {differ} run(s)."
    )  # fmt: skip
    return [(
        "D_detection_over_steps",
        "Figure D (`D_detection_over_steps`): detected pairs / violating pairs after every "
        f"{CHECKPOINT:,} training steps of the round, one line per seed, counted from the "
        "stored rows. "
        f"A round is {rounds}. {example}. {check}",
    ), *long_captions]  # fmt: skip


# --- E: share of seeds that detected each violating pair --------------------------------


def detected_names(run: dict[str, Any], operator: str, violating: list[str]) -> set[str]:
    """The violating pairs one run detected: those among the pairs its log has a mismatch for."""
    return set(violating) & {g["key"] for g in run["operators"][operator]["groups"]}


def pair_shares(
    out: Path, setting: str, operator: str, runs: list[dict[str, Any]]
) -> dict[str, Any]:
    """Per violating pair: the share of seeds that detected it, with the variable order."""
    check = violating_of(out, setting, operator, runs[0]["operators"][operator]["kept"])
    names = check["violating_groups"]
    counts = {name: 0 for name in names}
    for run in runs:
        for name in detected_names(run, operator, names):
            counts[name] += 1
    return {"kept": check["kept"], "share": {n: c / len(runs) for n, c in counts.items()}}


@traced
def figure_e(out: Path, figs: Path) -> Captions:
    """Per violating pair, the share of seeds that detected it, as one matrix per operator."""
    groups = with_violating(load_summary(out))
    if not groups:
        note("figure E: no setting has violating pairs")
        return []
    fig, axes = plt.subplots(
        1, len(groups), figsize=(9.5 * len(groups), 8), squeeze=False, gridspec_kw={"wspace": 0.45}
    )
    example, image = "", None
    shares: dict[tuple[str, str, str], float] = {}
    for ax, ((setting, operator), runs) in zip(axes[0], groups.items(), strict=True):
        found = pair_shares(out, setting, operator, runs)
        if any(len(parts_of(name)) != 2 for name in found["share"]):
            # A matrix needs exactly two places per pair.
            note(f"figure E: {title_of(setting, operator)} left out: not two places per pair")
            ax.axis("off")
            continue
        placed = [v for v in found["kept"] if v in PLACES] or found["kept"]
        cells = {tuple(parts_of(name)): share for name, share in found["share"].items()}
        shares.update({(setting, a, b): share for (a, b), share in cells.items()})
        rows = sorted({a for a, _ in cells})
        columns = sorted({b for _, b in cells})
        grid = np.full((len(rows), len(columns)), np.nan)
        for (a, b), share in cells.items():
            grid[rows.index(a), columns.index(b)] = share
        shades = plt.get_cmap("viridis").with_extremes(bad="#E0E0E0")
        image = ax.imshow(grid, cmap=shades, vmin=0, vmax=1)
        for (a, b), share in cells.items():
            ax.text(columns.index(b), rows.index(a), f"{share:.1f}", ha="center", va="center",
                    fontsize=FONT + 2, color="white" if share < 0.6 else "black")  # fmt: skip
        ax.set_xticks(range(len(columns)), [place(c, setting) for c in columns])
        ax.set_yticks(range(len(rows)), [place(r, setting) for r in rows])
        ax.set_ylabel(PLACES.get(placed[0], placed[0]))
        ax.set_xlabel(PLACES.get(placed[-1], placed[-1]))
        ax.set_title(f"{title_of(setting, operator)}, {len(runs)} seeds")
        if not example:
            (a, b), share = min(cells.items(), key=lambda item: (item[1], item[0]))
            example = (
                f"{title_of(setting, operator)}: the pair with {PLACES.get(found['kept'][0], '')} "
                f"{place(a, setting)} and {PLACES.get(found['kept'][1], '')} {place(b, setting)} "
                f"was detected in {share:.0%} of the seeds, the lowest share there"
            )
    if image is not None:
        fig.colorbar(
            image, ax=list(axes[0]), shrink=0.7, label="share of seeds that detected the pair"
        )
    never = [cell for cell, share in shares.items() if share == 0]
    always = sum(share == 1 for share in shares.values())
    same_place = bool(never) and all(a == b for _, a, b in never)
    fig.suptitle(
        f"{always} of {len(shares)} violating pairs were detected by every seed; {len(never)} by "
        "no seed"
        + (", all with both places equal" if same_place else "")
        + "\n(share of seeds that detected each violating pair; grey: not a violating pair)"
    )
    save(fig, figs, "E_detected_per_pair")
    return [(
        "E_detected_per_pair",
        "Figure E (`E_detected_per_pair`): for every violating pair, the share of seeds that "
        "detected it. "
        "A pair has two places (taxi and passenger, or hand and item), so it is one cell of a "
        f"matrix of places, not one cell of the grid. {example}.",
    ), *figure_e_diagonal(out, figs)]  # fmt: skip


# --- H: the edges taken away in condition 1e ---------------------------------------------


@traced
def figure_h(out: Path, figs: Path) -> Captions:
    """Grid of condition 1e: one row per edge taken away, one column per seed."""
    runs = [r for r in load_summary(out) if r["condition"] == "1e"]
    if not runs:
        note("figure H: no run of condition 1e")
        return []
    edges = sorted({r["dropped_edge"] for r in runs})
    seeds = sorted({r["seed"] for r in runs})
    # 0: restored. 1: never exposed. 2: exposed but not restored. NaN: no such run.
    grid = np.full((len(edges), len(seeds)), np.nan)
    for run in runs:
        state = 0 if run["restoration"]["restored"] else (
            1 if run["restoration"]["exposure"]["class"] == "never exposed" else 2
        )  # fmt: skip
        grid[edges.index(run["dropped_edge"]), seeds.index(run["seed"])] = state
    counts = [int((grid == k).sum()) for k in range(3)]
    fig, ax = plt.subplots(figsize=(13, 2.5 + 0.52 * len(edges)))
    shades = ListedColormap([BLUE, GREY, RED]).with_extremes(bad="white")
    ax.imshow(grid, cmap=shades, vmin=0, vmax=2, aspect="auto")
    labels = []
    for edge in edges:
        operator, parent, target = edge.split("|")
        labels.append(f"{operator}: {parent} -> {TARGETS.get(target, 'next ' + target)}")
    ax.set_yticks(range(len(edges)), labels)
    ax.set_xticks(range(len(seeds)), [str(s) for s in seeds])
    ax.set_xlabel("seed")
    # White lines between the cells.
    ax.set_xticks(np.arange(-0.5, len(seeds)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(edges)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    names = (
        "restored",
        "never exposed",
        "exposed but not restored",
    )
    key = [Patch(color=c, label=f"{n}: {k} runs")
           for c, n, k in zip((BLUE, GREY, RED), names, counts, strict=True)]  # fmt: skip
    ax.legend(handles=key, loc="upper center", bbox_to_anchor=(0.3, -0.12), frameon=False)
    back = sum(bool((row == 0).all()) for row in grid)
    title = (
        f"The edge taken away came back in {counts[0]} of {sum(counts)} runs "
        f"({back} of {len(edges)} edges, in every seed); in {counts[1]} runs it was never exposed"
    )
    if counts[2]:
        title += f"; in {counts[2]} it was exposed but did not come back"
    ax.set_title(title)
    save(fig, figs, "H_edges_restored")
    lost = sorted({e for e in edges if grid[edges.index(e)].max() >= 1})
    example = ""
    if lost:
        operator, parent, target = lost[0].split("|")
        example = (
            f" Example: the edge {parent} -> {TARGETS.get(target, 'next ' + target)} of {operator} "
            f"did not come back in {int((grid[edges.index(lost[0])] >= 1).sum())} of "
            f"{len(seeds)} seeds."
        )
    return [(
        "H_edges_restored",
        f"Figure H (`H_edges_restored`): {len(edges)} edges taken away one at a time, "
        f"{len(seeds)} seeds each: "
        f"restored in {counts[0]} runs, never exposed in {counts[1]}, exposed but not "
        f"restored in {counts[2]}.{example}",
    )]  # fmt: skip


# --- I: kinds of mismatch per detected pair ------------------------------------------------


@traced
def figure_i(out: Path, figs: Path) -> Captions:
    """Per detected pair: how many ground state mismatches of each kind, summed over seeds."""
    groups = {}
    for (setting, operator), runs in with_violating(load_summary(out)).items():
        totals: dict[str, dict[str, int]] = {}
        for run in runs:
            for group in run["operators"][operator]["groups"]:
                counts = totals.setdefault(group["key"], dict.fromkeys(KINDS, 0))
                for kind in KINDS:
                    counts[kind] += group["pairs"][kind]
        if totals:
            groups[(setting, operator)] = (runs, totals)
    if not groups:
        note("figure I: no run stored a detected pair")
        return []
    most = max(len(totals) for _, totals in groups.values())
    fig, axes = plt.subplots(
        1, len(groups), figsize=(10.5 * len(groups), 2.5 + 0.5 * most), squeeze=False,
        gridspec_kw={"wspace": 0.42},
    )  # fmt: skip
    example = ""
    seen_kinds: dict[str, set[str]] = {}
    for ax, ((setting, operator), (runs, totals)) in zip(axes[0], groups.items(), strict=True):
        names = sorted(totals)
        left = np.zeros(len(names))
        for kind, (_, colour) in KINDS.items():
            widths = np.array([totals[name][kind] for name in names], dtype=float)
            ax.barh(range(len(names)), widths, left=left, color=colour, edgecolor="white")
            left += widths
        ax.set_yticks(
            range(len(names)), [" / ".join(place(v, setting) for v in parts_of(n)) for n in names]
        )
        ax.invert_yaxis()
        ax.set_xlabel(f"ground state mismatches, summed over {len(runs)} seeds")
        ax.set_ylabel(PAIR_AXIS["taxi" if setting.startswith("taxi") else setting])
        ax.set_title(title_of(setting, operator))
        family = SETTINGS[setting].split(",")[0]
        seen_kinds.setdefault(family, set()).update(
            KINDS[k][0] for k in KINDS if any(totals[name][k] for name in names)
        )
        ax.grid(True, axis="x", alpha=0.3)
        if not example:
            name = names[0]
            said = ", ".join(f"{totals[name][k]} {KINDS[k][0]}" for k in KINDS if totals[name][k])
            where = " / ".join(place(v, setting) for v in parts_of(name))
            example = f"{title_of(setting, operator)}, the pair {where}: {said}"
    key = [Patch(color=c, label=f"{word} mismatch") for word, c in KINDS.values()]
    fig.legend(handles=key, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    order = [word for word, _ in KINDS.values()]
    said_kinds = "; ".join(
        f"{family}: " + ("only " if len(kinds) == 1 else "") + " and ".join(
            sorted(kinds, key=order.index)) + " mismatches"
        for family, kinds in seen_kinds.items()
    )  # fmt: skip
    suspects = any("suspect" in k for kinds in seen_kinds.values() for k in kinds)
    head = (
        "Kinds of ground state mismatch per detected pair" if suspects
        else "After the last repair no detected pair has a one-suspect mismatch left"
    )  # fmt: skip
    fig.suptitle(f"{head}\n({said_kinds})", y=1.03)
    save(fig, figs, "I_mismatch_kinds")
    return [(
        "I_mismatch_kinds",
        "Figure I (`I_mismatch_kinds`): for every detected pair, the number of ground state "
        "mismatches of "
        f"each kind in the log after the last repair, summed over seeds. {example}.",
    )]  # fmt: skip


FIGURES = {
    "B": figure_b, "C": figure_c, "D": figure_d, "E": figure_e,
    "F": figure_f, "G": figure_g, "H": figure_h, "I": figure_i,
}  # fmt: skip
