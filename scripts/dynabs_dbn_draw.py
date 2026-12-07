"""Drawing parts of the DBN-building GIFs: ground states, a DBN, a pair table, a frame.

Every frame is 1280 x 720 pixels; no text is smaller than 14 points. Variables are written
with short names (``taxi at`` for ``at(taxi,Location)``); a prime marks a next value.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Sequence
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from dynabs_plots_grabber import draw_line  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from reprel.core.state import State  # noqa: E402
from reprel.dynabs.render import cell_of, picture_of  # noqa: E402

FONT = 14
WIDTH, HEIGHT, DPI = 12.8, 7.2, 100
# Okabe-Ito colours.
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#9A9A9A",
)  # fmt: skip
DIFFER, TARGET_DIFFER = "#FFE08A", "#F6B3A0"
SPECIAL = {"reward": "reward", "terminated": "subtask ended"}
SLOT = re.compile(r"^[A-Z][A-Za-z]+$")


def short(name: str) -> str:
    """``at(taxi,Location)`` -> ``taxi at``; ``in(P,taxi)`` -> ``P in taxi``."""
    if name in SPECIAL:
        return SPECIAL[name]
    m = re.match(r"^(\w+)\((.*)\)$", name)
    if not m:
        return name
    pred, args = m.group(1), [a for a in m.group(2).split(",") if a and not SLOT.match(a)]
    if len(args) >= 2:
        return f"{args[0]} {pred} {args[1]}"
    return f"{args[0]} {pred}" if args else pred


def next_name(target: str) -> str:
    return SPECIAL.get(target, f"{short(target)}′")


def figure(title: str) -> Figure:
    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=DPI)
    fig.text(0.5, 0.965, title, ha="center", va="top", fontsize=FONT + 4, fontweight="bold")
    return fig


def caption(fig: Figure, text: str, y: float = 0.02) -> None:
    fig.text(0.5, y, "\n".join(textwrap.wrap(text, 110)), ha="center", va="bottom",
             fontsize=FONT + 1)  # fmt: skip


def rows_of(order: Sequence[str], *dbns: dict[str, list[str]]) -> list[str]:
    """The rows of a DBN drawing: the variables in ``order`` (then any other variable of the
    DBNs), the parents without a next value (fixed facts), then reward and subtask ended."""
    parents = {p for d in dbns for ps in d.values() for p in ps if p != "action"}
    # A listed target with no edge in any DBN (1g lists other-object nodes) is not drawn.
    targets = {t for d in dbns for t, ps in d.items() if t not in SPECIAL
               and (t in order or t in parents or any(p != "action" for p in ps))}
    names = [v for v in order if v in targets or v in parents]
    names += sorted(targets - set(names))
    names += sorted(parents - set(names))
    return names + [t for t in SPECIAL if any(t in d for d in dbns)]


def draw_dbn(
    ax: Axes,
    parents: dict[str, list[str]],
    marks: dict[tuple[str, str], tuple[str, bool]] | None = None,
    words: dict[tuple[str, str], str] | None = None,
    kept: set[str] | None = None,
    title: str = "",
    rows: Sequence[str] | None = None,
) -> None:
    """Variables now (left) and next (right), one row per variable, so a variable and its
    next value sit on the same line; edges from ``action`` are left out. ``rows`` fixes
    the rows (``rows_of``), so drawings of one operator line up.

    ``marks`` gives (colour, dashed) per edge; a marked edge not in ``parents`` is still
    drawn. Unmarked edges are grey. A variable not in ``kept`` is written in grey.
    """
    marks, words = marks or {}, words or {}
    rows = list(rows) if rows is not None else rows_of([], parents)
    n = len(rows)
    y = {name: n - 1 - i for i, name in enumerate(rows)}
    targets = {t for t in parents} | {t for _, t in marks}
    left = [r for r in rows if r not in SPECIAL]
    right = [r for r in rows if r in targets or r in SPECIAL]
    edges = {(p, t) for t, ps in parents.items() for p in ps if p != "action"} | set(marks)
    for p, t in sorted(edges, key=lambda e: e in marks):
        if p not in y or t not in y:
            continue
        colour, dashed = marks.get((p, t), ("#C8C8C8", False))
        heavy = (p, t) in marks
        ax.plot([0, 1], [y[p], y[t]], color=colour, linewidth=3.5 if heavy else 1.4,
                linestyle="--" if dashed else "-", zorder=3 if heavy else 1)  # fmt: skip
    for (p, t), word in words.items():
        if p in y and t in y:
            ax.text(0.5, 0.5 * (y[p] + y[t]), word, ha="center", va="center", fontsize=FONT,
                    fontweight="bold", color=marks.get((p, t), ("black", False))[0],
                    zorder=5, bbox={"facecolor": "white", "edgecolor": "none",
                                    "pad": 1})  # fmt: skip
    kept = kept if kept is not None else set(left)
    for name in left:
        ax.text(-0.05, y[name], short(name), ha="right", va="center", fontsize=FONT,
                color="black" if name in kept else GREY)  # fmt: skip
    for name in right:
        ax.text(1.05, y[name], next_name(name), ha="left", va="center", fontsize=FONT,
                color="black" if name in kept or name in SPECIAL else GREY)  # fmt: skip
    ax.scatter([0] * len(left), [y[v] for v in left], s=30, color="black", zorder=4)
    ax.scatter([1] * len(right), [y[v] for v in right], s=30, color="black", zorder=4)
    ax.set_xlim(-1.15, 2.15)
    ax.set_ylim(-0.7, n - 0.3)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=FONT + 1)


def draw_switches(ax: Axes, atoms: Sequence[str], own: str) -> None:
    """Three switches in a row: lit when on, a lock mark when locked, dots when dusty."""
    names = sorted({re.search(r"\((\w+)\)", a).group(1) for a in atoms} | {"s1", "s2", "s3"})  # type: ignore[union-attr]
    for k, s in enumerate(names):
        on, locked, dusty = (f"{p}({s})" in atoms for p in ("on", "locked", "dusty"))
        ax.add_patch(Rectangle((k * 1.2, 0), 1, 1, facecolor=ORANGE if on else "#F4F4F4",
                               edgecolor="black", linewidth=3.5 if s == own else 1.5))  # fmt: skip
        ax.text(k * 1.2 + 0.5, -0.15, s + (" (S)" if s == own else ""), ha="center",
                va="top", fontsize=FONT)  # fmt: skip
        ax.text(k * 1.2 + 0.5, 0.55, "on" if on else "off", ha="center", va="center",
                fontsize=FONT)  # fmt: skip
        if locked:
            ax.text(k * 1.2 + 0.5, 0.2, "locked", ha="center", va="center", fontsize=FONT,
                    color=RED, fontweight="bold")  # fmt: skip
        if dusty:
            for dx in (0.15, 0.85):
                ax.add_patch(Circle((k * 1.2 + dx, 0.85), 0.06, color=GREY))
    ax.set_xlim(-0.2, len(names) * 1.2)
    ax.set_ylim(-0.6, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")


PASSENGER_COLOURS = (BLUE, ORANGE, GREEN, PURPLE)
TAXI_YELLOW = "#F5C400"


def taxi_names(state: State, own: str) -> dict[str, str]:
    """Passenger -> its label: ``P`` for the subtask's passenger, ``Q1``, ``Q2`` for the others."""
    others = sorted(p for p in state.objects_of_type("passenger") if p != own)
    return {own: "P", **{p: f"Q{i + 1}" for i, p in enumerate(others)}}


def taxi_words(state: State, own: str) -> list[str]:
    """The ground state in words, one line per thing: the taxi, then each passenger."""
    picture = picture_of(state)
    names = taxi_names(state, own)
    cell = {p: c for p, c in picture.waiting}
    goal = dict(picture.destinations)
    lines = [f"taxi at {_cell(picture.taxi)}"]
    for p in sorted(names, key=lambda q: names[q]):
        if p in picture.delivered:
            lines.append(f"{names[p]} delivered")
            continue
        where = "in taxi" if p in picture.carried else f"at {_cell(cell.get(p))}"
        lines.append(f"{names[p]} {where} → dest {_cell(goal.get(p))}")
    return lines


def _cell(c: tuple[int, int] | None) -> str:
    return "-" if c is None else f"({c[0]},{c[1]})"


def draw_taxi(ax: Axes, state: State, own: str, cells: set[tuple[int, int]]) -> None:
    """A Taxi ground state, large: the taxi a yellow square, each passenger a disc with its
    label (P: the subtask's passenger), its destination a ring of the same colour, a
    carried passenger a disc on the taxi; ``cells`` outlined in red (they differ)."""
    picture = picture_of(state)
    names = taxi_names(state, own)
    colour = {p: PASSENGER_COLOURS[i % len(PASSENGER_COLOURS)]
              for i, p in enumerate(sorted(names, key=lambda q: names[q]))}  # fmt: skip
    for r in range(picture.height):
        for c in range(picture.width):
            free = (r, c) in picture.free
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor="white" if free else "#555555",
                                   edgecolor="#D0D0D0", linewidth=0.8))  # fmt: skip
    for (r, c), side in picture.walls:
        (x0, y0), (x1, y1) = {"north": ((0, 0), (1, 0)), "south": ((0, 1), (1, 1)),
                              "west": ((0, 0), (0, 1)), "east": ((1, 0), (1, 1))}[side]
        ax.plot([c + x0, c + x1], [r + y0, r + y1], color="black", linewidth=4)
    ax.add_patch(Rectangle((0, 0), picture.width, picture.height, fill=False,
                           edgecolor="black", linewidth=4))  # fmt: skip
    if picture.taxi is not None:
        r, c = picture.taxi
        ax.add_patch(Rectangle((c + 0.06, r + 0.06), 0.88, 0.88, facecolor=TAXI_YELLOW,
                               edgecolor="black", linewidth=2, zorder=2))  # fmt: skip
    sharing: dict[tuple[int, int], int] = {}
    for p, (r, c) in picture.destinations:
        if p in picture.delivered:
            continue
        # Several destinations in one cell: nested rings.
        k = sharing.get((r, c), 0)
        sharing[(r, c)] = k + 1
        ax.add_patch(Circle((c + 0.5, r + 0.5), 0.45 - 0.09 * k, fill=False,
                            edgecolor=colour[p], linewidth=3.5, zorder=3))  # fmt: skip
    for p, (r, c) in picture.waiting:
        ax.add_patch(Circle((c + 0.5, r + 0.5), 0.31, color=colour[p], zorder=4))
        ax.text(c + 0.5, r + 0.5, names[p], ha="center", va="center", color="white",
                fontsize=FONT, fontweight="bold", zorder=5)  # fmt: skip
    if picture.taxi is not None:
        r, c = picture.taxi
        for k, p in enumerate(picture.carried):
            x = c + 0.5 + 0.22 * (k - (len(picture.carried) - 1) / 2)
            ax.add_patch(Circle((x, r + 0.5), 0.22, color=colour[p], zorder=4))
            ax.text(x, r + 0.5, names[p], ha="center", va="center", color="white",
                    fontsize=FONT - 2 if len(names[p]) > 1 else FONT, fontweight="bold",
                    zorder=5)  # fmt: skip
    for r, c in cells:
        ax.add_patch(Rectangle((c, r), 1, 1, fill=False, edgecolor=RED, linewidth=3.5,
                               linestyle="--", zorder=6))  # fmt: skip
    for c in range(picture.width):
        ax.text(c + 0.5, -0.15, str(c), ha="center", va="bottom", fontsize=FONT, color=GREY)
    for r in range(picture.height):
        ax.text(-0.15, r + 0.5, str(r), ha="right", va="center", fontsize=FONT, color=GREY)
    ax.set_xlim(-0.6, picture.width + 0.05)
    ax.set_ylim(picture.height + 0.05, -0.75)
    ax.set_aspect("equal")
    ax.axis("off")


def changed_cells(state: State, other: State) -> set[tuple[int, int]]:
    """Cells of the location atoms of ``state`` that ``other`` does not have."""
    found = set()
    for atom in state.atoms - other.atoms:
        for arg in atom.args:
            if arg.startswith("l_"):
                found.add(cell_of(arg))
    return found


def draw_state(ax: Axes, domain: str, state: State, atoms: Sequence[str], own: str,
               title: str, other: State | None = None) -> None:  # fmt: skip
    """One ground state with the drawing of its domain; for Taxi, the state in words below,
    the lines that differ from ``other`` in red."""
    if domain == "taxi":
        draw_taxi(ax, state, own, changed_cells(state, other) if other else set())
        mine = taxi_words(state, own)
        theirs = taxi_words(other, own) if other else mine
        for k, line in enumerate(mine):
            differs = line not in theirs
            ax.text(0.02, -0.03 - 0.08 * k, line, transform=ax.transAxes, ha="left",
                    va="top", fontsize=FONT, color=RED if differs else "black",
                    fontweight="bold" if differs else "normal")  # fmt: skip
    elif domain == "grabber":
        draw_line(ax, list(atoms), own)
    else:
        draw_switches(ax, atoms, own)
    ax.set_title(title, fontsize=FONT + 1, fontweight="bold")


def pair_table(ax: Axes, columns: Sequence[str], rows: Sequence[Sequence[str]],
               differ: Sequence[int], target_col: int) -> None:  # fmt: skip
    """Two rows (A, B): every variable, the action and the target; differing cells shaded."""
    cells = [["A", *rows[0]], ["B", *rows[1]]]
    table = ax.table(cellText=cells, colLabels=["", *columns], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(FONT)
    table.scale(1, 2.0)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_text_props(fontweight="bold")
        elif c - 1 == target_col:
            cell.set_facecolor(TARGET_DIFFER)
        elif c - 1 in differ:
            cell.set_facecolor(DIFFER)
    ax.axis("off")


def score_table(ax: Axes, rows: Sequence[dict[str, Any]], chosen: int, note: str) -> None:
    """Candidates' scores: abstraction share, DBN share, kept, unsupported, edges."""
    head = ["candidate", "abstraction\nshare", "DBN\nshare", "kept\nvariables",
            "unsupported\nedges", "edges"]  # fmt: skip
    cells = [[str(r["index"]), f"{r['abstraction_share']:.4f}", f"{r['dbn_share']:.4f}",
              str(r["kept"]), str(r["unsupported"]), str(r["edges"])] for r in rows]  # fmt: skip
    table = ax.table(cellText=cells, colLabels=head, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(FONT)
    table.scale(1, 1.8)
    for (r, _), cell in table.get_celld().items():
        if r == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_height(cell.get_height() * 1.7)
        elif rows[r - 1]["index"] == chosen:
            cell.set_facecolor("#CFE3F3")
    ax.set_title(note, fontsize=FONT)
    ax.axis("off")
