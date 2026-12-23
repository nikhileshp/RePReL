"""Draw an Office World or a Box World ground state as a grid picture.

As in ``reprel.legacy.dynabs.render`` (Taxi), everything is read from the state itself, so a ground
state stored in a log can be drawn without the domain object.

Office World: cells from the location objects (``l_x_y``, y grows upwards, so row ``y = 0`` is
drawn at the bottom), thin walls from ``wall(cell, dir)``, the items from their static ``at``
atoms (rooms a-d, mail, coffee, the office), plants from ``plant``, the agent from its ``at``.
An item the agent is ``with`` is ticked; a ``delivered`` one is drawn faded.

Box World: cells from the location objects (``l_r_c``, row 0 at the top), every placed object
from ``at``. A key is a square of its colour (``color`` atoms), a lock a square of its colour
with a padlock, the gem a white diamond; a box is its content cell left of its lock cell, so
the two are drawn as one framed pair (``inside``). The agent is a dark circle. A key the agent
``own``s is shown beside the grid.
"""

from __future__ import annotations

from matplotlib.axes import Axes
from matplotlib.colors import is_color_like
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

from reprel.core.state import State

FONT = 14
AGENT_COLOUR = "#333333"
GRID_EDGE = "#C8C8C8"

# ----------------------------------------------------------------------- Office World
# Thin-wall side of a cell per direction, as ((x0, y0), (x1, y1)) offsets from the cell's
# bottom-left corner (y grows upwards).
OFFICE_SIDES: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {
    "up": ((0, 1), (1, 1)),
    "down": ((0, 0), (1, 0)),
    "left": ((0, 0), (0, 1)),
    "right": ((1, 0), (1, 1)),
}
# Fill and label of each Office World item.
OFFICE_STYLE: dict[str, tuple[str, str]] = {
    "a": ("#DDEBF7", "A"),
    "b": ("#DDEBF7", "B"),
    "c": ("#DDEBF7", "C"),
    "d": ("#DDEBF7", "D"),
    "mail": ("#FBE3C8", "mail"),
    "coffee": ("#E8D9C8", "coffee"),
    "office": ("#D7EBD3", "office"),
}
PLANT_COLOUR = "#2E8B57"


def xy_of(location: str) -> tuple[int, int]:
    """The two numbers of a location name such as ``l_3_6``."""
    _, first, second = location.split("_")
    return int(first), int(second)


def _agent(ax: Axes, x: float, y: float) -> None:
    """The agent: a dark circle with a white rim."""
    ax.add_patch(Circle((x, y), 0.28, facecolor=AGENT_COLOUR, edgecolor="white",
                        linewidth=2, zorder=8))  # fmt: skip


def _plant(ax: Axes, x: float, y: float) -> None:
    """A plant: three green leaves on a brown pot."""
    ax.add_patch(Polygon([(x - 0.16, y - 0.32), (x + 0.16, y - 0.32), (x + 0.2, y - 0.1),
                          (x - 0.2, y - 0.1)], facecolor="#A0522D", zorder=4))  # fmt: skip
    for dx, dy in ((-0.14, 0.05), (0.14, 0.05), (0.0, 0.18)):
        ax.add_patch(Circle((x + dx, y + dy), 0.14, facecolor=PLANT_COLOUR, zorder=5))


def draw_office_state(ax: Axes, state: State, title: str = "") -> None:
    """Draw one Office World ground state on ``ax``."""
    cells = {xy_of(o) for o in state.objects_of_type("location")}
    if not cells:
        raise ValueError("the state has no location objects, so there is no grid to draw")
    width = max(x for x, _ in cells) + 1
    height = max(y for _, y in cells) + 1
    for x, y in cells:
        ax.add_patch(Rectangle((x, y), 1, 1, facecolor="white", edgecolor=GRID_EDGE,
                               linewidth=0.8, zorder=1))  # fmt: skip
    with_agent = {a.args[0] for a in state.atoms_with("with")}
    delivered = {a.args[0] for a in state.atoms_with("delivered")}
    agent: tuple[int, int] | None = None
    for atom in state.atoms_with("at"):
        thing, location = atom.args
        x, y = xy_of(location)
        if thing == "agent":
            agent = (x, y)
            continue
        fill, label = OFFICE_STYLE.get(thing, ("#EEEEEE", thing))
        faded = thing in delivered
        ax.add_patch(Rectangle((x + 0.04, y + 0.04), 0.92, 0.92, facecolor=fill,
                               edgecolor="#888888", linewidth=1, alpha=0.4 if faded else 1,
                               zorder=2))  # fmt: skip
        small = len(label) > 1
        ax.text(x + 0.5, y + (0.72 if small else 0.5), label + (" ✓" if thing in
                with_agent else ""), ha="center", va="center", fontsize=FONT - (3 if small
                else -4), fontweight="bold", color="#222222", zorder=6)  # fmt: skip
    for atom in state.atoms_with("plant"):
        x, y = xy_of(atom.args[0])
        _plant(ax, x + 0.5, y + 0.5)
    for atom in state.atoms_with("wall"):
        x, y = xy_of(atom.args[0])
        (x0, y0), (x1, y1) = OFFICE_SIDES[atom.args[1]]
        ax.plot([x + x0, x + x1], [y + y0, y + y1], color="black", linewidth=3.5,
                solid_capstyle="round", zorder=7)  # fmt: skip
    if agent is not None:
        # Below an item's label, so both stay visible when the agent stands on an item.
        _agent(ax, agent[0] + 0.5, agent[1] + 0.4)
    ax.set_xlim(-0.1, width + 0.1)
    ax.set_ylim(-0.1, height + 0.1)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=FONT + 2)


# ------------------------------------------------------------------------- Box World
GEM = "gem"
OTHER_COLOUR = "#9A9A9A"


def _colour(name: str | None) -> str:
    """A matplotlib colour for a Box World colour name (grey when matplotlib lacks it)."""
    return name if name is not None and is_color_like(name) else OTHER_COLOUR


def _padlock(ax: Axes, x: float, y: float) -> None:
    """A padlock centred at (x, y): a white body with a shackle above it."""
    ax.add_patch(FancyBboxPatch((x - 0.17, y - 0.08), 0.34, 0.26, boxstyle="round,pad=0.02",
                                facecolor="white", edgecolor="black", linewidth=1.5,
                                zorder=5))  # fmt: skip
    ax.add_patch(Circle((x, y - 0.1), 0.11, fill=False, edgecolor="black", linewidth=2.5,
                        zorder=4))  # fmt: skip


def _key(ax: Axes, x: float, y: float) -> None:
    """A key glyph centred at (x, y): a ring and a bit, in white with a black edge."""
    ax.add_patch(Circle((x - 0.15, y), 0.1, facecolor="white", edgecolor="black",
                        linewidth=1.5, zorder=5))  # fmt: skip
    ax.add_patch(Rectangle((x - 0.05, y - 0.035), 0.3, 0.07, facecolor="white",
                           edgecolor="black", linewidth=1.2, zorder=5))  # fmt: skip
    ax.add_patch(Rectangle((x + 0.15, y), 0.06, 0.1, facecolor="white", edgecolor="black",
                           linewidth=1.2, zorder=5))  # fmt: skip


def _gem(ax: Axes, x: float, y: float) -> None:
    """The gem: a white diamond."""
    ax.add_patch(Polygon([(x, y - 0.3), (x + 0.26, y), (x, y + 0.3), (x - 0.26, y)],
                         facecolor="white", edgecolor="black", linewidth=2, zorder=5))  # fmt: skip


def draw_boxworld_state(ax: Axes, state: State, title: str = "") -> None:
    """Draw one Box World ground state on ``ax`` (row 0 at the top)."""
    cells = {xy_of(o) for o in state.objects_of_type("location")}
    if not cells:
        raise ValueError("the state has no location objects, so there is no grid to draw")
    height = max(r for r, _ in cells) + 1
    width = max(c for _, c in cells) + 1
    colour = {a.args[0]: a.args[1] for a in state.atoms_with("color")}
    kind = {o.name: o.type for o in state.objects}
    for r, c in cells:
        ax.add_patch(Rectangle((c, r), 1, 1, facecolor="#F2F2F2", edgecolor=GRID_EDGE,
                               linewidth=0.8, zorder=1))  # fmt: skip
    place: dict[str, tuple[int, int]] = {}
    for atom in state.atoms_with("at"):
        place[atom.args[0]] = xy_of(atom.args[1])
    for thing, (r, c) in place.items():
        if thing == "agent":
            continue
        fill = "white" if thing == GEM else _colour(colour.get(thing))
        ax.add_patch(Rectangle((c + 0.06, r + 0.06), 0.88, 0.88, facecolor=fill,
                               edgecolor="black", linewidth=1.2, zorder=2))  # fmt: skip
        if thing == GEM:
            _gem(ax, c + 0.5, r + 0.5)
        elif kind.get(thing) == "lock":
            _padlock(ax, c + 0.5, r + 0.55)
        else:
            _key(ax, c + 0.5, r + 0.5)
    # A box still on the grid: a heavy frame around its content and its lock.
    for atom in state.atoms_with("inside"):
        lock, content = atom.args
        if lock in place and content in place:
            r, c = place[content]
            ax.add_patch(Rectangle((c + 0.02, r + 0.02), 1.96, 0.96, fill=False,
                                   edgecolor="black", linewidth=3.5, zorder=3))  # fmt: skip
    if "agent" in place:
        r, c = place["agent"]
        _agent(ax, c + 0.5, r + 0.5)
    # A key the agent holds, beside the grid.
    for atom in state.atoms_with("own"):
        held = atom.args[0]
        ax.add_patch(Rectangle((width + 0.3, 0.06), 0.88, 0.88, facecolor="white" if held ==
                               GEM else _colour(colour.get(held)), edgecolor="black",
                               linewidth=1.2))  # fmt: skip
        ax.text(width + 0.74, 1.2, "held", ha="center", va="top", fontsize=FONT)
    right = width + (1.4 if state.atoms_with("own") else 0.1)
    ax.add_patch(Rectangle((0, 0), width, height, fill=False, edgecolor="black", linewidth=3,
                           zorder=6))  # fmt: skip
    ax.set_xlim(-0.1, right)
    ax.set_ylim(height + 0.1, -0.1)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=FONT + 2)
