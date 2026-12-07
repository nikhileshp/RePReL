"""Experiment 1: one GIF per run showing how the final DBN was built.

Frames, in order (see ``dynabs_dbn_story`` for how the pairs are found from the stored rows):
the start (the candidate DBNs scored on round 0's log); per round, by the step at which the
pair first appeared: an edge from one suspect, several suspects (with the LLM pick in 1c
or "wait for data"), a replaced pick, a 1d removal, and once per run an other-object and a
mixed ground state mismatch; the end of a round with several candidates (their scores);
the final DBN next to the simulator check's. A round with more than ``LIMIT`` (12) new edges
shows the first ``FULL`` in full and one frame listing the rest.

Writes ``<figs>/<run>.gif`` and ``<figs>/<run>/frame_NN.png``.

Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_dbn_gif.py \
        --out results/dynabs/exp1/llm/llama3.3-70b --runs 1b_taxi_p2_3000
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from dynabs_dbn_draw import (
    BLUE,
    FONT,
    GREEN,
    ORANGE,
    PURPLE,
    RED,
    REMOVED,
    caption,
    cross,
    draw_before_after,
    draw_dbn,
    draw_state,
    figure,
    next_name,
    pair_table,
    rows_of,
    score_table,
    short,
    taxi_legend,
    taxi_names,
)  # fmt: skip
from dynabs_dbn_story import (
    ReplayMismatch,
    Rows,
    load,
    mixed_pair,
    other_object_pair,
    pair_for,
    record_of,
    replay,
)  # fmt: skip
from dynabs_exp1_edges import setting_of
from dynabs_exp1_starts import dbn_target
from PIL import Image

from reprel.dynabs.evaluate import edge_check, model_test
from reprel.dynabs.rows import view_of
from reprel.dynabs.score import score
from reprel.logging.runlog import run_log

FULL, LIMIT = 3, 12
SECONDS, LONG = 3.5, 5.0
FIGS = Path("results/dynabs/exp1/figs/dbn_gifs")


@dataclass
class Frame:
    """One frame: when it happened (for the order) and how to draw it."""

    round: int
    step: float
    draw: Callable[[], Any]
    seconds: float = SECONDS
    edge: bool = False
    text: str = ""
    op: str = ""
    seq: int = 0  # place in the loop's own order of changes
    add: list[tuple[str, str]] = field(default_factory=list)
    drop: list[tuple[str, str]] = field(default_factory=list)
    # The DBN before and after this frame's change, set by ``sequence`` once frames are in
    # order; the drawing reads them from here.
    box: dict[str, Any] = field(default_factory=dict)


def _kept(parents: dict[str, list[str]]) -> set[str]:
    edges = {(p, t) for t, ps in parents.items() for p in ps}
    kept = {p for p, t in edges if t in ("reward", "terminated")}
    while True:
        more = {p for p, t in edges if t in kept} - kept
        if not more:
            return kept - {"action"}
        kept |= more


def _with(parents: dict[str, list[str]], add: list[tuple[str, str]],
          drop: list[tuple[str, str]] = ()) -> dict[str, list[str]]:  # type: ignore[assignment]
    out = {t: [p for p in ps if (p, t) not in drop] for t, ps in parents.items()}
    for p, t in add:
        if p not in out.setdefault(t, []):
            out[t].append(p)
    return out


def pair_frame(ctx: dict[str, Any], rows: Rows, pair: tuple[int, int], target: str,
               suspects: list[str], box: dict[str, Any], marks: dict[Any, Any],
               words: dict[Any, str], title: str, text: str) -> Any:
    """States A and B (left), the DBN before and after (right), the pair as a two-row
    table, the caption."""
    a, b = pair
    fig = figure(title)
    differ = [j for j, _ in enumerate(rows.columns) if rows.cols[a, j] != rows.cols[b, j]]
    action = rows.actions[int(rows.action[a])]
    taxi = ctx["domain"] == "taxi"
    states = {a: rows.state(a), b: rows.state(b)}
    for k, (r, name) in enumerate(((a, "A"), (b, "B"))):
        place = (0.005 + 0.315 * k, 0.43, 0.305, 0.455) if taxi else (0.01 + 0.235 * k, 0.40,
                                                                    0.225, 0.48)  # fmt: skip
        ax = fig.add_axes(place)
        draw_state(ax, ctx["domain"], states[r], rows.atoms(r), ctx["own"],
                   f"{name} (step {int(rows.step[r]):,})",
                   states[b if r == a else a])  # fmt: skip
    if taxi:
        taxi_legend(fig.add_axes((0.655, 0.295, 0.34, 0.21)), taxi_names(states[a], ctx["own"]))
    draw_before_after(fig.add_axes((0.635, 0.50, 0.36, 0.42) if taxi
                                   else (0.49, 0.36, 0.50, 0.56)),
                      box["before"], box["after"], marks, words, _kept, ctx["rows"])
    columns = [short(c) for c in rows.columns] + ["action", next_name(target)]
    values = [[_place(rows.value(r, c)) for c in rows.columns]
              + [action, _place(rows.target_value(r, target))] for r in (a, b)]  # fmt: skip
    pair_table(fig.add_axes((0.02, 0.135, 0.96, 0.15) if taxi else (0.02, 0.14, 0.96, 0.18)),
               columns, values, differ, len(rows.columns) + 1)  # fmt: skip
    caption(fig, text)
    return fig


def _place(text: str) -> str:
    """``l_7_5`` -> ``(7,5)``, as the Taxi pictures and their text write a location."""
    return re.sub(r"l_(\d+)_(\d+)", r"(\1,\2)", text)


def build(out: Path, run: str, figs: Path) -> Path:
    """All frames of one run, the PNGs and the GIF."""
    record = record_of(out, run)
    story = replay(record, out)
    domain = record["domain"]
    frames: list[Frame] = []
    shown = {"other-object": False, "mixed": False}
    record["_layout"] = {}
    for op, rounds in story.items():
        rows0 = load(rounds[0]["rows"])
        dbns = [c[x]["parents"] for rd in record["rounds"] for c in rd["candidates"][op]
                for x in ("before", "after")]  # fmt: skip
        record["_layout"][op] = rows_of(rows0.columns, *dbns, _truth(out, record, op))
        ctx = {"domain": domain, "own": rows0.own, "run": run, "rows": record["_layout"][op]}
        old_ties: list[Any] = []
        frames.append(Frame(-1, 0, _start(record, op, rounds, rows0), LONG, op=op))
        for rd in rounds:
            rows = load(rd["rows"]) if rd["round"] else rows0
            new_ties = [t for t in rd["ties"] if t not in old_ties]
            old_ties = list(rd["ties"])
            frames += _changes(ctx, record, op, {**rd, "ties": new_ties}, rows)
            for kind in ("other-object", "mixed"):
                if not shown[kind] and rd["round"] == 0:
                    found = _mismatch(ctx, op, rd, rows, kind)
                    if found:
                        frames.append(found)
                        shown[kind] = True
    for i, f in enumerate(frames):
        f.seq = i
    frames = sequence(_shorten(frames), story)
    for f in frames:
        f.box["rows"] = record["_layout"].get(f.op)
    frames.insert(len(story), Frame(-1, 0.5, _legend(record), LONG))
    for r, rd in enumerate(record["rounds"]):
        if any(len(c) > 1 for c in rd["candidates"].values()):
            at = max(i for i, f in enumerate(frames) if f.round <= r) + 1
            frames.insert(at, Frame(r, float("inf"), _round_end(record, r)))
    for op in story:
        frames.append(Frame(99, 0, _final(out, record, op), LONG))
    folder = figs / run
    folder.mkdir(parents=True, exist_ok=True)
    images, durations = [], []
    for i, frame in enumerate(frames):
        fig = frame.draw()
        path = folder / f"frame_{i:02d}.png"
        fig.savefig(path, dpi=100)
        plt.close(fig)
        images.append(Image.open(path).convert("RGB").quantize(colors=128))
        durations.append(int(frame.seconds * 1000))
    gif = figs / f"{run}.gif"
    images[0].save(gif, save_all=True, append_images=images[1:], duration=durations, loop=0)
    return gif


def _start(record: dict[str, Any], op: str, rounds: list[Any], rows0: Rows) -> Callable[[], Any]:
    def draw() -> Any:
        cands = record["rounds"][0]["candidates"][op]
        llm = record["condition"] != "1g"
        title = (f"{record['run']}: start, operator {op}" + (f" ({len(cands)} candidate DBNs "
                 "from the LLM)" if llm else " (one DBN without edges)"))  # fmt: skip
        fig = figure(title)
        n = len(cands)
        for k, c in enumerate(cands):
            ax = fig.add_axes((0.01 + k / n, 0.42 if llm and n > 1 else 0.14,
                               1 / n - 0.02, 0.44 if llm and n > 1 else 0.70))  # fmt: skip
            first = c["index"] == 0 and n > 1
            draw_dbn(ax, c["before"]["parents"], kept=_kept(c["before"]["parents"]),
                     rows=record["_layout"][op],
                     title=f"candidate {c['index']}" + (" (trained first, by order)" if first
                                                         else ""))  # fmt: skip
        if llm and n > 1:
            scores = _start_scores(record, op, cands, rounds[0]["rows"])
            score_table(fig.add_axes((0.08, 0.16, 0.84, 0.22)), scores, -1,
                        "scores shown for reference: the starting DBNs on round 0's trajectories")
            caption(fig, "Scoring ranks whole DBNs, it does not pick edges. Round 0 trains "
                         "candidate 0 because it comes first. After each round every candidate "
                         "is updated and scored on that round's trajectories; the best-scored "
                         "one is trained in the next round.")  # fmt: skip
        else:
            caption(fig, "1g starts from a DBN without edges: nothing is kept, so every key "
                         "is the same until the trajectories show an edge.")  # fmt: skip
        return fig

    return draw


LEGEND = (
    (BLUE, False, "added from a singleton conflict set"),
    (ORANGE, True, "non-singleton conflict set: at least one of them is needed"),
    (PURPLE, False, "LLM pick in a non-singleton conflict set (provisional, 1c)"),
    (RED, REMOVED, "removed (1d), or an LLM pick replaced by data: crossed out"),
    (GREEN, False, "final frame: correct (needed, the simulator check)"),
    (RED, False, "final frame: wrong (added by the loop, not needed)"),
    (ORANGE, False, "final frame: spurious (left from the start, not needed)"),
    (PURPLE, True, "final frame: missing (needed, not in the final DBN)"),
)


def _legend(record: dict[str, Any]) -> Callable[[], Any]:
    def draw() -> Any:
        fig = figure("How to read the frames")
        names = sorted({v for rows in record["_layout"].values() for v in rows
                        if v not in ("reward", "terminated")})  # fmt: skip
        lines = [f"{short(v)}  =  {v}" for v in names]
        fig.text(0.04, 0.88, "Short names\n" + "\n".join(lines), ha="left", va="top",
                 fontsize=FONT, linespacing=1.4)  # fmt: skip
        fig.text(0.04, 0.88 - 0.048 * (len(lines) + 2),
                 "A prime (′) marks the next value. In a DBN a\n"
                 "predicate and its next value sit on one line;\n"
                 "edges from the action are not drawn.\n"
                 "Grey names: not kept. Table: shaded cells\n"
                 "differ between A and B; the target in red.\n"
                 "Ground states are rebuilt from the recorded row\n"
                 "(other objects named in order).\n"
                 "Taxi pictures have their own legend on each frame;\n"
                 "(row,col) = location l_row_col.",
                 ha="left", va="top", fontsize=FONT, linespacing=1.4)  # fmt: skip
        ax = fig.add_axes((0.52, 0.14, 0.46, 0.74))
        for k, (colour, dashed, words) in enumerate(LEGEND):
            y = len(LEGEND) - k
            if dashed == REMOVED:
                ax.plot([0, 0.12], [y, y], color="#9A9A9A", linewidth=3)
                cross(ax, 0.06, y)
            else:
                ax.plot([0, 0.12], [y, y], color=colour, linewidth=3.5,
                        linestyle="--" if dashed else "-")  # fmt: skip
            ax.text(0.16, y, words, va="center", fontsize=FONT)
        ax.set_xlim(0, 1.6)
        ax.set_ylim(0.3, len(LEGEND) + 0.7)
        ax.axis("off")
        caption(fig, "Each pair shown is an example pair from the trajectories; the loop "
                     "decides from all pairs of the round. Frames go per operator, one change "
                     "each, in the order of the change's first example pair; each frame's "
                     "'before' DBN is the previous frame's 'after'.")
        return fig

    return draw


def _start_scores(record: dict[str, Any], op: str, cands: list[Any], path: Path) -> list[Any]:
    from dynabs_dbn_story import _table  # the stored rows with their out-of-scope part
    from dynabs_exp1 import problem_of

    from reprel.abstraction.dbn import make_dbn
    from reprel.dynabs.model import restrict

    table, arrays = _table(path)
    view = view_of(table, arrays, arrays["scope"], table.columns)
    nodes = restrict(problem_of(record["domain"], record["passengers"] or 1,
                                record["condition"]).node_sets()[op])  # fmt: skip
    found = []
    for c in cands:
        dbn = make_dbn(nodes, c["before"]["parents"])
        ledger = model_test(view, dbn, full_state=True, limit=300)
        report = edge_check(view, dbn, full_state=True, limit=300)
        s = score(view, dbn, ledger, report, 1, 300)
        found.append({"index": c["index"], "abstraction_share": s.abstraction_share,
                      "dbn_share": s.dbn_share, "kept": s.kept, "unsupported": s.unsupported,
                      "edges": s.edges})  # fmt: skip
    return found


BASIS_WORDS = {
    "proven": "singleton conflict set",
    "edge_check_missing": "singleton conflict set",
    "tie_data": "singleton conflict set: settles the tie",
}


def _changes(ctx: dict[str, Any], record: dict[str, Any], op: str, rd: dict[str, Any],
             rows: Rows) -> list[Frame]:  # fmt: skip
    """One frame per change of the round (and per tie waiting for data), each with the
    edges it adds and drops; ``sequence`` sets the DBN before and after each."""
    frames = []
    r = rd["round"]
    for _, changes in rd["decisions"]:
        for c in changes:
            edge = (c.parent, c.target)
            if c.action == "remove":
                f = Frame(r, float("inf") - 1, lambda: None, op=op, drop=[edge],
                          text=f"{short(c.parent)} → {next_name(c.target)} removed")
                f.draw = _removal(record, op, r, c, f.box)
            elif c.basis == "tie_llm":
                best = record["rounds"][-1]["best"][op]
                tie = next(t for t in record["candidates"][op][best]["picks"]
                           if t["target"] == c.target and t["chosen"] == c.parent)
                pair = pair_for(rows, c.target, tie["candidates"])
                f = Frame(r, float(rows.step[pair[1]]) if pair else 0, lambda: None, op=op,
                          add=[edge])  # fmt: skip
                f.draw = _tie(ctx, record, op, r, c, tie, rows, pair, f.box)
            else:
                pair = pair_for(rows, c.target, [c.parent])
                f = Frame(r, float(rows.step[pair[1]]) if pair else 0, lambda: None,
                          edge=True, op=op, add=[edge],
                          drop=[(c.replaced, c.target)] if c.replaced else [],
                          text=f"{short(c.parent)} → {next_name(c.target)} (step "
                               f"{int(rows.step[pair[1]]) if pair else '?':,})")  # fmt: skip
                f.draw = _edge(ctx, record, op, r, c, rows, pair, f.box)
            frames.append(f)
    if record["condition"] != "1c":
        for tie in rd["ties"]:
            pair = pair_for(rows, tie["target"], tie["candidates"])
            if pair:
                f = Frame(r, float(rows.step[pair[1]]), lambda: None, op=op)
                f.draw = _wait(ctx, record, op, r, tie, rows, pair, f.box)
                frames.append(f)
    return frames


def _edge(ctx: Any, record: Any, op: str, r: int, c: Any, rows: Rows, pair: Any,
          box: dict[str, Any]) -> Callable[[], Any]:  # fmt: skip
    def draw() -> Any:
        edge = (c.parent, c.target)
        drop = [(c.replaced, c.target)] if c.replaced else []
        marks = {edge: (BLUE, False), **{d: (RED, REMOVED) for d in drop}}
        words = {edge: BASIS_WORDS.get(c.basis, "added"), **{d: "replaced" for d in drop}}
        how = (" (found by the check of the target's own parents)"
               if c.basis == "edge_check_missing" else "")  # fmt: skip
        settle = (f" It replaces the LLM's provisional pick {short(c.replaced)}." if c.replaced
                  else "")  # fmt: skip
        text = (f"Example pair from the trajectories: same abstract state, same action, the "
                f"{next_name(c.target)} differs, and only '{short(c.parent)}' differs (the other "
                f"objects agree). The loop adds {short(c.parent)} → {next_name(c.target)}{how}, "
                f"deciding from all pairs of the round's trajectories.{settle}")  # fmt: skip
        if pair is None:
            fig = figure(f"{record['run']}, {op}, round {r}: add {short(c.parent)} → "
                         f"{next_name(c.target)}")  # fmt: skip
            draw_before_after(fig.add_axes((0.15, 0.15, 0.7, 0.72)), box["before"],
                              box["after"], marks, words, _kept, record["_layout"][op])
            caption(fig, "No pair of rows with only this predicate differing was found in the "
                         "round's trajectories; the edge came from the check of the target's "
                         "parents.")
            return fig
        return pair_frame(ctx, rows, pair, c.target, [c.parent], box, marks, words,
                          f"{record['run']}, {op}, round {r}: singleton conflict set",
                          text)  # fmt: skip

    return draw


def _tie(ctx: Any, record: Any, op: str, r: int, c: Any, tie: Any, rows: Rows, pair: Any,
         box: dict[str, Any]) -> Callable[[], Any]:  # fmt: skip
    def draw() -> Any:
        suspects = list(tie["candidates"])
        marks = {(s, c.target): (ORANGE, True) for s in suspects}
        marks[(c.parent, c.target)] = (PURPLE, False)
        words = {(c.parent, c.target): f"LLM picks {short(c.parent)} (provisional)",
                 **{(s, c.target): "at least one of" for s in suspects if s != c.parent}}
        text = (f"Example pair from the trajectories: same abstract state, same action, the "
                f"{next_name(c.target)} differs, and the predicates of a non-singleton "
                f"conflict set differ together: at "
                f"least one of {', '.join(short(s) for s in suspects)}. No pair of the round "
                f"separates them. 1c: the LLM picks {short(c.parent)}, kept as provisional "
                f"until data settles the tie.")  # fmt: skip
        if pair is None:
            fig = figure(f"{record['run']}, {op}, round {r}: non-singleton conflict set")
            draw_before_after(fig.add_axes((0.15, 0.15, 0.7, 0.72)), box["before"],
                              box["after"], marks, words, _kept, record["_layout"][op])
            caption(fig, text)
            return fig
        return pair_frame(ctx, rows, pair, c.target, suspects, box, marks, words,
                          f"{record['run']}, {op}, round {r}: non-singleton conflict set", text)

    return draw


def _wait(ctx: Any, record: Any, op: str, r: int, tie: Any, rows: Rows, pair: Any,
          box: dict[str, Any]) -> Callable[[], Any]:  # fmt: skip
    def draw() -> Any:
        suspects = list(tie["candidates"])
        marks = {(s, tie["target"]): (ORANGE, True) for s in suspects}
        words = {(suspects[0], tie["target"]): "at least one of"}
        text = (f"Example pair from the trajectories: the predicates of a non-singleton "
                f"conflict set differ together "
                f"({', '.join(short(s) for s in suspects)}); at least one of them is needed. "
                f"{record['condition']}: wait for data; no edge is added.")
        return pair_frame(ctx, rows, pair, tie["target"], suspects, box, marks, words,
                          f"{record['run']}, {op}, round {r}: non-singleton conflict set", text)

    return draw


def _removal(record: Any, op: str, r: int, c: Any, box: dict[str, Any]) -> Callable[[], Any]:
    def draw() -> Any:
        edge = (c.parent, c.target)
        fig = figure(f"{record['run']}, {op}, round {r}: removal")
        draw_before_after(fig.add_axes((0.15, 0.15, 0.7, 0.72)), box["before"], box["after"],
                          {edge: (RED, REMOVED)}, {edge: "removed"}, _kept,
                          record["_layout"][op])  # fmt: skip
        caption(fig, f"{short(c.parent)} → {next_name(c.target)} removed: the test still "
                     f"passes on the trajectories without it (parent value combinations in them: "
                     f"{c.coverage}; groups in which the parent varied: {c.varied}).")
        return fig

    return draw


def _mismatch(ctx: Any, op: str, rd: Any, rows: Rows, kind: str) -> Frame | None:
    target = "reward"
    if kind == "other-object":
        pair = other_object_pair(rows, target)
        status = "missing-predicate conflict"
        text = ("Example pair from the trajectories: same abstract state, same action, the reward "
                "differs, and no predicate in scope differs: only the other objects do: a "
                "missing-predicate conflict. No edge is added.")
    else:
        pair = mixed_pair(rows, target, rd["after"].get(target, []))
        status = "mixed conflict set"
        text = ("Example pair from the trajectories: same abstract state, same action, the reward "
                "differs; a predicate in scope and the other objects both differ: a mixed "
                "conflict set, no conclusion. No edge is added.")
    if pair is None:
        return None

    f = Frame(rd["round"], float(rows.step[pair[1]]), lambda: None, op=op)

    def draw() -> Any:
        return pair_frame(ctx, rows, pair, target, [], f.box, {}, {},
                          f"{ctx['run']}, {op}, round {rd['round']}: {kind}, {status}",
                          text)  # fmt: skip

    f.draw = draw
    return f


def _round_end(record: dict[str, Any], r: int) -> Callable[[], Any]:
    def draw() -> Any:
        rd = record["rounds"][r]
        fig = figure(f"{record['run']}: end of round {r}")
        ops = list(rd["candidates"])
        for k, op in enumerate(ops):
            rows = [{"index": c["index"], **{x: c["ranked"]["score"][x] for x in (
                "abstraction_share", "dbn_share", "kept", "unsupported", "edges")}}
                for c in rd["candidates"][op]]  # fmt: skip
            score_table(fig.add_axes((0.05, 0.55 - 0.4 * k, 0.9, 0.3)), rows,
                        rd["best"][op], f"{op}: scores on round {r}'s trajectories (best shaded)")
        caption(fig, "Scoring ranks whole DBNs, it does not pick edges. The best-scored "
                     "candidate is trained in the next round.")
        return fig

    return draw


def _truth(out: Path, record: dict[str, Any], op: str) -> dict[str, list[str]]:
    """The simulator check's parents of every target (edges between variables only)."""
    key = json.loads((out / "keys" / f"{setting_of(record)}.json").read_text())
    true = key["operators"][op]
    variables = set(true["variables"])
    return {dbn_target(t): [p for p in ps if p in variables]
            for t, ps in true["true_parents"].items()}  # fmt: skip


def _final(out: Path, record: dict[str, Any], op: str) -> Callable[[], Any]:
    def draw() -> Any:
        truth = _truth(out, record, op)
        variables = set(json.loads((out / "keys" / f"{setting_of(record)}.json").read_text())
                        ["operators"][op]["variables"])  # fmt: skip
        best = record["rounds"][-1]["best"][op]
        cand = record["candidates"][op][best]
        final = cand["final"]["parents"]
        added = {(c["parent"], c["target"]) for c in cand["changes"]
                 if c["action"] in ("add", "replace")}  # fmt: skip
        needed = {(p, t) for t, ps in truth.items() for p in ps}
        end = {(p, t) for t, ps in final.items() for p in ps if p in variables}
        kept = _kept(final)
        compared = {(p, t) for p, t in needed if t in ("reward", "terminated") or t in kept}
        marks: dict[Any, Any] = {}
        for e in end:
            marks[e] = (GREEN, False) if e in needed else (RED, False) if e in added else \
                (ORANGE, False)
        for e in compared - end:
            marks[e] = (PURPLE, True)
        fig = figure(f"{record['run']}, {op}: final DBN and the simulator check")
        layout = record["_layout"][op]
        draw_dbn(fig.add_axes((0.01, 0.16, 0.48, 0.72)), final, marks, None, kept,
                 "final DBN", rows=layout)  # fmt: skip
        draw_dbn(fig.add_axes((0.51, 0.16, 0.48, 0.72)),
                 {t: ps for t, ps in truth.items() if t in final}, None, None, None,
                 "simulator check (needed edges)", rows=layout)  # fmt: skip
        count = {name: sum(1 for m in marks.values() if m[0] == colour)
                 for name, colour in (("correct", GREEN), ("wrong", RED), ("spurious", ORANGE),
                                      ("missing", PURPLE))}  # fmt: skip
        success = record["final_training"]["final_success"]
        picks = [p for p in cand.get("unconfirmed_picks", [])]
        kept_picks = "".join(f" LLM pick {short(p['chosen'])} → {next_name(p['target'])} kept, "
                             "never tested by data (unconfirmed)." for p in picks)
        caption(fig, f"Green: correct ({count['correct']}); red: wrong, added by the loop "
                     f"({count['wrong']}); orange: spurious, left from the start "
                     f"({count['spurious']}); dashed purple: missing ({count['missing']}; "
                     f"edges between DBN predicates only). Run's success: {success}. Grey "
                     f"names: not kept.{kept_picks}")
        return fig

    return draw


def _order(frames: list[Frame], story: dict[str, Any]) -> list[Frame]:
    """By round, then operator, then the step of the frame's first example pair."""
    ops = list(story)
    return sorted(frames, key=lambda f: (f.round, ops.index(f.op) if f.op in ops else -1,
                                         f.step))  # fmt: skip


def _shorten(frames: list[Frame]) -> list[Frame]:
    """In a round and operator with more than LIMIT edge frames, keep FULL and put the rest
    in one summary frame that adds all of their edges."""
    out: list[Frame] = []
    for key in sorted({(f.round, f.op) for f in frames}):
        these = sorted((f for f in frames if (f.round, f.op) == key), key=lambda f: f.step)
        edges = [f for f in these if f.edge]
        if len(edges) <= LIMIT:
            out += these
            continue
        rest = edges[FULL:]
        out += [f for f in these if not f.edge or f in edges[:FULL]]
        summary = Frame(key[0], rest[0].step, lambda: None, op=key[1],
                        add=[e for f in rest for e in f.add],
                        drop=[e for f in rest for e in f.drop], seq=rest[0].seq)  # fmt: skip
        summary.draw = _summary(key[0], key[1], [f.text for f in rest], summary)
        out.append(summary)
    return out


def sequence(frames: list[Frame], story: dict[str, Any]) -> list[Frame]:
    """Order the frames and give each its DBN before and after: per operator and round,
    the first frame starts from the stored DBN before the round, each next frame from the
    previous frame's DBN after, and the last DBN after must be the stored one. Frames are
    in the order of their first example pair; if that order cannot give the stored DBN (an
    edge dropped before it is added), the loop's own order of changes is used."""
    ordered = _order(frames, story)
    for op, rounds in story.items():
        for rd in rounds:
            these = [f for f in ordered if f.op == op and f.round == rd["round"]]
            if not _chain(these, rd):
                these.sort(key=lambda f: f.seq)
                if not _chain(these, rd):
                    raise ReplayMismatch(f"{op} round {rd['round']}: frames do not give the "
                                         "stored DBN")  # fmt: skip
    for f in ordered:
        f.box.setdefault("before", {})
        f.box.setdefault("after", f.box["before"])
    return ordered


def _chain(frames: list[Frame], rd: dict[str, Any]) -> bool:
    dbn = rd["before"]
    for f in frames:
        if any(p not in dbn.get(t, []) for p, t in f.drop):
            return False
        f.box["before"] = dbn
        dbn = f.box["after"] = _with(dbn, f.add, f.drop)
    return _edges(dbn) == _edges(rd["after"])


def _edges(dbn: dict[str, list[str]]) -> set[tuple[str, str]]:
    return {(p, t) for t, ps in dbn.items() for p in ps}


def _summary(r: int, op: str, lines: list[str], frame: Frame) -> Callable[[], Any]:
    def draw() -> Any:
        fig = figure(f"{op}, round {r}: {len(lines)} more edges from singleton conflict sets")
        fig.text(0.03, 0.86, "\n".join(lines[:16]), ha="left", va="top", fontsize=FONT)
        added = {e: (BLUE, False) for e in frame.add}
        draw_before_after(fig.add_axes((0.36, 0.15, 0.62, 0.72)), frame.box["before"],
                          frame.box["after"], added, {}, _kept, frame.box["rows"])
        caption(fig, "Each added from a singleton conflict set (blue); the step "
                     "is where its first example pair appears in the round's trajectories.")
        return fig

    return draw


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and write the GIFs."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--runs", nargs="*", default=None)
    parser.add_argument("--conditions", nargs="*", default=None)
    parser.add_argument("--figs", default=str(FIGS))
    args = parser.parse_args(argv)
    out, figs = Path(args.out), Path(args.figs)
    with run_log("dynabs_exp1_dbn_gif", out, sys.argv[1:] if argv is None else argv):
        runs = args.runs or sorted(p.stem for p in (out / "runs").glob("*.json")
                                   if p.stem.split("_")[0] in (args.conditions or []))
        for run in runs:
            print(build(out, run, figs), flush=True)  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
