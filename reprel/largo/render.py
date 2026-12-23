"""Draw a lifted two-slice graph (one operator) as a PNG, and save it as JSON.

Left column: the Now slice (candidate parents, the action at the bottom). Right column:
the Next slice (reward and termination at the top, then the next value of every column
that has one). An edge is an arrow from a Now node to a Next node.

Fill: nodes Unroll keeps are filled; derived nodes (joins, aggregates) have a dashed
outline; nodes about other objects (name-free sets over Q) are drawn in orange.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from reprel.abstraction.nodes import ACTION, REWARD, TERMINATED  # noqa: E402

from .graph import LiftedGraph  # noqa: E402
from .table import Column  # noqa: E402

KEPT, PLAIN, OTHER, EDGE = "#CFE3F7", "white", "#F5A623", "#3B6EA5"


def _short(name: str) -> str:
    return name.replace("exists ", "∃").replace("Location", "L").replace(" & ", " ∧ ")


def graph_to_json(
    graph: LiftedGraph, statics: Sequence[str], derived: dict[str, tuple[str, ...]] | None = None
) -> dict[str, object]:
    """Edges, priors used and the kept set, for storing next to the picture."""
    return {
        "edges": [list(e) for e in graph.edges()],
        "kept": sorted(graph.kept(statics, derived)),
        "untested": sorted(map(list, graph.untested)),
    }


def draw(
    graph: LiftedGraph,
    columns: Sequence[Column],
    title: str,
    path: str | Path,
    *,
    hide_unused: bool = True,
) -> Path:
    """Write the picture of ``graph`` to ``path`` (PNG) and return the path.

    With ``hide_unused``, Now nodes with no edge and Next nodes with no parents are left out
    (reward and termination are always shown), so large scopes stay readable.
    """
    statics = [c.name for c in columns if c.static]
    derived = {c.name: tuple(c.bases) for c in columns if c.derived}
    kept = graph.kept(statics, derived)
    by_name = {c.name: c for c in columns}
    edges = graph.edges()
    used_now = {p for p, _ in edges}
    used_next = {t for _, t in edges}
    now = [c.name for c in columns if not hide_unused or c.name in used_now or c.name in kept]
    now.append(ACTION)
    nxt = [REWARD, TERMINATED] + [
        c.name
        for c in columns
        if not c.static
        and not c.derived
        and (not hide_unused or c.name in used_next or c.name in kept)
    ]
    rows = max(len(now), len(nxt), 3)
    fig, ax = plt.subplots(figsize=(11, 0.55 * rows + 1.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.5, rows + 0.3)
    ax.axis("off")
    ax.set_title(title, fontsize=12, loc="left")
    ax.text(2.0, rows, "Now (t)", ha="center", fontsize=11, weight="bold")
    ax.text(8.0, rows, "Next (t+1)", ha="center", fontsize=11, weight="bold")

    def y_of(i: int, n: int) -> float:
        return rows - 1 - i * (rows - 1) / max(n - 1, 1) if n > 1 else rows - 1

    pos_now = {name: (2.0, y_of(i, len(now))) for i, name in enumerate(now)}
    pos_next = {name: (8.0, y_of(i, len(nxt))) for i, name in enumerate(nxt)}

    def box(name: str, x: float, y: float, filled: bool) -> None:
        col = by_name.get(name)
        edge = OTHER if col is not None and col.other else "#444444"
        style = "--" if col is not None and col.derived else "-"
        face = KEPT if filled else PLAIN
        ax.add_patch(
            FancyBboxPatch(
                (x - 1.75, y - 0.22),
                3.5,
                0.44,
                boxstyle="round,pad=0.02",
                facecolor=face,
                edgecolor=edge,
                linestyle=style,
                linewidth=1.4,
            )  # fmt: skip
        )
        ax.text(x, y, _short(name), ha="center", va="center", fontsize=8.5)

    for name, (x, y) in pos_now.items():
        box(name, x, y, name in kept)
    for name, (x, y) in pos_next.items():
        box(name, x, y, name in kept or name in (REWARD, TERMINATED))
    for p, t in edges:
        if p in pos_now and t in pos_next:
            (x0, y0), (x1, y1) = pos_now[p], pos_next[t]
            ax.add_patch(
                FancyArrowPatch(
                    (x0 + 1.75, y0),
                    (x1 - 1.75, y1),
                    arrowstyle="-|>",
                    mutation_scale=10,
                    color=EDGE,
                    linewidth=1.0,
                    alpha=0.8,
                    linestyle=":" if (p, t) in graph.untested else "-",
                )  # fmt: skip
            )
    ax.text(
        0.1, -0.45,
        "filled = kept by Unroll   dashed box = derived node   orange = other objects (set over Q)",
        fontsize=8, color="#555555",
    )  # fmt: skip
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def save(graph: LiftedGraph, columns: Sequence[Column], title: str, stem: str | Path) -> Path:
    """Write ``<stem>.png`` and ``<stem>.json``; return the PNG path."""
    stem = Path(stem)
    statics = [c.name for c in columns if c.static]
    derived = {c.name: tuple(c.bases) for c in columns if c.derived}
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(
        json.dumps(graph_to_json(graph, statics, derived), indent=1)
    )
    return draw(graph, columns, title, stem.with_suffix(".png"))


def contact_sheet(paths: Sequence[str | Path], out: str | Path) -> Path:
    """Stack several PNGs vertically into one picture (start above the finals)."""
    images = [plt.imread(str(p)) for p in paths]
    heights = [im.shape[0] for im in images]
    width = max(im.shape[1] for im in images)
    fig = plt.figure(figsize=(width / 130, sum(heights) / 130))
    top = 1.0
    for im, h in zip(images, heights, strict=True):
        frac = h / sum(heights)
        ax = fig.add_axes((0, top - frac, im.shape[1] / width, frac))
        ax.imshow(im)
        ax.axis("off")
        top -= frac
    out = Path(out)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out
