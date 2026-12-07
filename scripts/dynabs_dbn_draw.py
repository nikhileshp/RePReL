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
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

from reprel.core.state import State  # noqa: E402
from reprel.dynabs.render import cell_of, picture_of  # noqa: E402
from reprel.dynabs.render_grid import draw_boxworld_state, draw_office_state  # noqa: E402

FONT = 14
WIDTH, HEIGHT, DPI = 12.8, 7.2, 100
# Okabe-Ito colours.
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#9A9A9A",
)  # fmt: skip
DIFFER, TARGET_DIFFER = "#FFE08A", "#F6B3A0"
SPECIAL = {"reward": "reward", "terminated": "termination"}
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
    DBNs), the parents without a next value (fixed facts), then reward and termination."""
    parents = {p for d in dbns for ps in d.values() for p in ps if p != "action"}
    # A listed target with no edge in any DBN (1g lists other-object nodes) is not drawn.
    targets = {t for d in dbns for t, ps in d.items() if t not in SPECIAL
               and (t in order or t in parents or any(p != "action" for p in ps))}
    names = [v for v in order if v in targets or v in parents]
    names += sorted(targets - set(names))
    names += sorted(parents - set(names))
    return names + [t for t in SPECIAL if any(t in d for d in dbns)]


REMOVED = "x"  # marks style of a removed edge: crossed out


def cross(ax: Axes, x: float, y: float) -> None:
    """A red X at (x, y), marking a removed edge."""
    ax.plot([x], [y], marker="x", markersize=22, markeredgewidth=5, color="#E00000",
            zorder=6)  # fmt: skip


def draw_dbn(
    ax: Axes,
    parents: dict[str, list[str]],
    marks: dict[tuple[str, str], tuple[str, bool]] | None = None,
    words: dict[tuple[str, str], str] | None = None,
    kept: set[str] | None = None,
    title: str = "",
    rows: Sequence[str] | None = None,
    x0: float = 0.0,
    labels: str = "both",
    limits: bool = True,
) -> None:
    """Variables now (left) and next (right), one row per variable, so a variable and its
    next value sit on the same line; edges from ``action`` are left out. ``rows`` fixes
    the rows (``rows_of``), so drawings of one operator line up.

    ``marks`` gives (colour, dashed) per edge, dashed ``REMOVED`` for a removed edge (grey,
    crossed out with a red X); a marked edge not in ``parents`` is still
    drawn. Unmarked edges are grey. A variable not in ``kept`` is written in grey.
    ``x0`` shifts the drawing, ``labels`` ("both", "left", "right") says which names are
    written, and ``limits=False`` leaves the axes' limits to the caller (two DBNs in one).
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
        if dashed == REMOVED:
            # A removed edge: drawn in grey, crossed out with a red X.
            ax.plot([x0, x0 + 1], [y[p], y[t]], color="#9A9A9A", linewidth=3, zorder=3)
            cross(ax, x0 + 0.25, y[p] + 0.25 * (y[t] - y[p]))
            continue
        ax.plot([x0, x0 + 1], [y[p], y[t]], color=colour, linewidth=3.5 if heavy else 1.4,
                linestyle="--" if dashed else "-", zorder=3 if heavy else 1)  # fmt: skip
    # Edge words go under the DBN, each after a sample of its edge, so no name is covered.
    shown = [(e, w) for e, w in words.items() if e[0] in y and e[1] in y]
    for k, ((p, t), word) in enumerate(shown):
        colour, dashed = marks.get((p, t), ("black", False))
        yy = -0.9 - 0.75 * k
        if dashed == REMOVED:
            ax.plot([-1.0, -0.6], [yy, yy], color="#9A9A9A", linewidth=3)
            cross(ax, -0.8, yy)
        else:
            ax.plot([-1.0, -0.6], [yy, yy], color=colour, linewidth=3.5,
                    linestyle="--" if dashed else "-")  # fmt: skip
        ax.text(-0.5, yy, word, ha="left", va="center",
                fontsize=FONT, wrap=True, color=colour if dashed != REMOVED
                else "#E00000")  # fmt: skip
    kept = kept if kept is not None else set(left)
    for name in left if labels in ("both", "left") else []:
        ax.text(x0 - 0.05, y[name], short(name), ha="right", va="center", fontsize=FONT,
                color="black" if name in kept else GREY)  # fmt: skip
    for name in right if labels in ("both", "right") else []:
        ax.text(x0 + 1.05, y[name], next_name(name), ha="left", va="center", fontsize=FONT,
                color="black" if name in kept or name in SPECIAL else GREY)  # fmt: skip
    ax.scatter([x0] * len(left), [y[v] for v in left], s=30, color="black", zorder=4)
    ax.scatter([x0 + 1] * len(right), [y[v] for v in right], s=30, color="black", zorder=4)
    if not limits:
        return
    ax.set_xlim(-1.15, 2.15)
    ax.set_ylim(-0.7 - 0.75 * len(shown), n - 0.3)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=FONT + 1)


GAP = 1.6  # x of the "after" DBN in ``draw_before_after``


def draw_before_after(ax: Axes, before: dict[str, list[str]], after: dict[str, list[str]],
                      marks: dict[Any, Any], words: dict[Any, str], kept: Any,
                      rows: Sequence[str]) -> None:  # fmt: skip
    """The DBN before (left) and after (right) one event, on shared rows: names now on the
    far left, next on the far right; the event's edges are marked in the "after" DBN."""
    n = len(rows)
    draw_dbn(ax, before, {}, {}, kept(before), rows=rows, labels="left", limits=False)
    draw_dbn(ax, after, marks, words, kept(after), rows=rows, x0=GAP, labels="right",
             limits=False)  # fmt: skip
    for x, word in ((0.5, "before"), (GAP + 0.5, "after")):
        ax.text(x, n - 0.25, word, ha="center", va="bottom", fontsize=FONT,
                fontweight="bold")  # fmt: skip
    ax.annotate("", xy=(GAP - 0.15, n - 0.05), xytext=(1.15, n - 0.05),
                arrowprops={"arrowstyle": "->", "lw": 2})
    ax.set_xlim(-1.4, GAP + 2.75)
    ax.set_ylim(-0.7 - 0.75 * sum(1 for e in words if e[0] in rows and e[1] in rows),
                n + 0.35)  # fmt: skip
    ax.axis("off")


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


def car(ax: Axes, x: float, y: float, w: float, h: float, window: str = "#CFE8F7") -> None:
    """A taxi: yellow body, a cabin whose window has ``window``'s colour, two wheels."""
    ax.add_patch(FancyBboxPatch((x, y + 0.42 * h), w, 0.38 * h,
                                boxstyle="round,pad=0,rounding_size=0.06", facecolor=TAXI_YELLOW,
                                edgecolor="black", linewidth=1.3, zorder=3))  # fmt: skip
    ax.add_patch(Polygon([(x + 0.22 * w, y + 0.44 * h), (x + 0.33 * w, y + 0.08 * h),
                          (x + 0.70 * w, y + 0.08 * h), (x + 0.82 * w, y + 0.44 * h)],
                         facecolor=TAXI_YELLOW, edgecolor="black", linewidth=1.3, zorder=3))
    ax.add_patch(Polygon([(x + 0.33 * w, y + 0.42 * h), (x + 0.39 * w, y + 0.16 * h),
                          (x + 0.65 * w, y + 0.16 * h), (x + 0.72 * w, y + 0.42 * h)],
                         facecolor=window, edgecolor="black", linewidth=0.8, zorder=4))
    for dx in (0.25, 0.75):
        ax.add_patch(Circle((x + dx * w, y + 0.84 * h), 0.13 * h, color="black", zorder=4))


def person(ax: Axes, cx: float, top: float, h: float, colour: str) -> None:
    """A passenger: head and body in its colour."""
    ax.add_patch(Circle((cx, top + 0.17 * h), 0.17 * h, color=colour, zorder=5))
    ax.add_patch(Polygon([(cx - 0.32 * h, top + h), (cx - 0.24 * h, top + 0.38 * h),
                          (cx + 0.24 * h, top + 0.38 * h), (cx + 0.32 * h, top + h)],
                         color=colour, zorder=5))


def flag(ax: Axes, x: float, top: float, h: float, colour: str) -> None:
    """A destination: a flag in its passenger's colour."""
    ax.plot([x, x], [top, top + h], color="black", linewidth=1.6, zorder=5)
    ax.add_patch(Polygon([(x, top), (x + 0.45 * h, top + 0.2 * h), (x, top + 0.4 * h)],
                         facecolor=colour, edgecolor="black", linewidth=0.6, zorder=5))


def passenger_colours(names: dict[str, str]) -> dict[str, str]:
    """Passenger -> colour: P blue, Q1 orange, Q2 green."""
    return {p: PASSENGER_COLOURS[i % len(PASSENGER_COLOURS)]
            for i, p in enumerate(sorted(names, key=lambda q: names[q]))}  # fmt: skip


def draw_taxi(ax: Axes, state: State, own: str, cells: set[tuple[int, int]]) -> None:
    """A Taxi ground state with icons: the taxi a car (lower half of its cell; the window in
    a passenger's colour when that passenger is inside), a waiting passenger a person (top
    left) with a small label, a destination a flag of its passenger's colour (top right);
    ``cells`` (they differ from the other ground state) outlined in red."""
    picture = picture_of(state)
    names = taxi_names(state, own)
    colour = passenger_colours(names)
    for r in range(picture.height):
        for c in range(picture.width):
            free = (r, c) in picture.free
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor="white" if free else "#555555",
                                   edgecolor="#D8D8D8", linewidth=0.8))  # fmt: skip
    for (r, c), side in picture.walls:
        (x0, y0), (x1, y1) = {"north": ((0, 0), (1, 0)), "south": ((0, 1), (1, 1)),
                              "west": ((0, 0), (0, 1)), "east": ((1, 0), (1, 1))}[side]
        ax.plot([c + x0, c + x1], [r + y0, r + y1], color="black", linewidth=4)
    ax.add_patch(Rectangle((0, 0), picture.width, picture.height, fill=False,
                           edgecolor="black", linewidth=4))  # fmt: skip
    if picture.taxi is not None:
        r, c = picture.taxi
        inside = [p for p in picture.carried]
        car(ax, c + 0.06, r + 0.58, 0.88, 0.40, colour[inside[0]] if inside else "#CFE8F7")
    # Upper half of a cell: a waiting passenger (left) with its label, its flag (right).
    placed: dict[tuple[int, int], int] = {}
    for p, (r, c) in picture.waiting:
        k = placed.get((r, c), 0)
        placed[(r, c)] = k + 1
        person(ax, c + 0.2 + 0.2 * k, r + 0.03, 0.62, colour[p])
        ax.text(c + 0.41 + 0.2 * k, r + 0.25, names[p], ha="left", va="center", fontsize=9,
                color=colour[p], fontweight="bold", zorder=6)  # fmt: skip
    flags: dict[tuple[int, int], int] = {}
    for p, (r, c) in picture.destinations:
        if p in picture.delivered:
            continue
        k = flags.get((r, c), 0)
        flags[(r, c)] = k + 1
        flag(ax, c + 0.7 - 0.1 * k, r + 0.03, 0.62, colour[p])
    for r, c in cells:
        ax.add_patch(Rectangle((c, r), 1, 1, fill=False, edgecolor="#E00000", linewidth=3,
                               zorder=7))  # fmt: skip
    for c in range(picture.width):
        ax.text(c + 0.5, -0.15, str(c), ha="center", va="bottom", fontsize=11, color=GREY)
    for r in range(picture.height):
        ax.text(-0.15, r + 0.5, str(r), ha="right", va="center", fontsize=11, color=GREY)
    ax.set_xlim(-0.6, picture.width + 0.05)
    ax.set_ylim(picture.height + 0.05, -0.6)
    ax.set_aspect("equal")
    ax.axis("off")


def taxi_legend(ax: Axes, names: dict[str, str]) -> None:
    """What the icons of a Taxi picture mean, drawn with the same icons, in a box."""
    colour = passenger_colours(names)
    order = sorted(names, key=lambda q: names[q])
    others = [p for p in order if names[p] != "P"]

    def people(x: float, y: float) -> None:
        for k, p in enumerate(others):
            person(ax, x + 0.3 + 0.55 * k, y - 0.35, 0.75, colour[p])

    items: list[tuple[Any, str]] = [
        (lambda x, y: car(ax, x, y - 0.2, 0.9, 0.5), "taxi"),
        (lambda x, y: car(ax, x, y - 0.2, 0.9, 0.5, colour[order[0]]),
         "taxi carrying P (window in P's colour)"),
        (lambda x, y: person(ax, x + 0.45, y - 0.35, 0.75, colour[order[0]]),
         "P: the subtask's passenger (blue)"),
    ]
    if others:
        items.append((people, ", ".join(names[p] for p in others) + ": other passengers"))
    items += [
        (lambda x, y: flag(ax, x + 0.3, y - 0.35, 0.7, colour[order[0]]),
         "flag: a destination, in its passenger's colour"),
        (lambda x, y: ax.add_patch(Rectangle((x + 0.1, y - 0.35), 0.7, 0.7, fill=False,
                                             edgecolor="#E00000", linewidth=3)),
         "red box: the cell differs between A and B"),
    ]
    for k, (draw, words) in enumerate(items):
        draw(0.0, float(k))
        ax.text(1.4, k, words, va="center", ha="left", fontsize=12)
    ax.add_patch(Rectangle((-0.3, -0.7), 13.2, len(items) + 0.2, fill=False,
                           edgecolor="#BBBBBB", linewidth=1))  # fmt: skip
    ax.text(-0.3, -0.8, "Taxi pictures (rebuilt from the recorded rows)", fontsize=12,
            fontweight="bold", va="bottom")  # fmt: skip
    ax.set_xlim(-0.4, 13.0)
    ax.set_ylim(len(items) - 0.4, -1.6)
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
        names = taxi_names(state, own)
        colour = {names[p]: c for p, c in passenger_colours(names).items()}
        for k, line in enumerate(mine):
            differs = line not in theirs
            ax.text(0.02, -0.03 - 0.08 * k, line + ("   ◀ changed" if differs else ""),
                    transform=ax.transAxes, ha="left", va="top", fontsize=FONT,
                    color=colour.get(line.split(" ")[0], "black"),
                    fontweight="bold" if differs else "normal")  # fmt: skip
    elif domain == "grabber":
        draw_line(ax, list(atoms), own)
    elif domain == "office":
        draw_office_state(ax, state)
    elif domain == "boxworld":
        draw_boxworld_state(ax, state)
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
    """Candidates' scores: the abstraction share and the DBN share (headed "conflicts in
    ground state", by abstract state and by the target's parents), kept, unsupported, edges."""
    head = ["candidate", "conflicts in\nground state\n(abstract state)",
            "conflicts in\nground state\n(target's parents)", "kept\npredicates",
            "unsupported\nedges", "edges"]  # fmt: skip
    cells = [[str(r["index"]), f"{r['abstraction_share']:.4f}", f"{r['dbn_share']:.4f}",
              str(r["kept"]), str(r["unsupported"]), str(r["edges"])] for r in rows]  # fmt: skip
    table = ax.table(cellText=cells, colLabels=head, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(FONT)
    table.scale(1, 1.6)
    # The two conflict columns are wider; the narrow ones give them room.
    widths = (0.8, 1.45, 1.45, 0.8, 0.9, 0.6)
    for (_, c), cell in table.get_celld().items():
        cell.set_width(cell.get_width() * widths[c])
    for (r, _), cell in table.get_celld().items():
        if r == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_height(cell.get_height() * 1.9)  # three-line headers
            cell.set_height(cell.get_height() * 1.7)
        elif rows[r - 1]["index"] == chosen:
            cell.set_facecolor("#CFE3F3")
    ax.set_title(note, fontsize=FONT)
    ax.axis("off")
