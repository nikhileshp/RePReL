"""Draw a Taxi ground state as a grid picture.

Everything is read from the state itself: the cells from its location objects (a cell
with no location object is a blocked cell), the walls from its ``wall(cell, direction)``
atoms, the taxi and the waiting passengers from ``at``, the carried ones from ``in``, the
destinations from ``dest`` and the delivered ones from ``delivered``. Nothing here needs
the domain object or the layout text, so a ground state stored in a log can be drawn.

A cell is split into three bands, top to bottom: the taxi (a small car, with the
passengers it carries beside it), the passengers standing in the cell (a filled circle
and the name), and the destinations that lie in the cell (a dashed empty circle with the
passenger's name).

The depots (R, G, Y, B) are not part of a ground state. When the caller passes them, their
cells are shaded in the depot's colour (the caller's key says which colour is which).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from reprel.core.state import State

Cell = tuple[int, int]

# Smallest font size of anything drawn (points).
FONT = 14
# One colour per passenger, in name order; none of them is a depot colour.
PASSENGER_COLOURS = ("#6A3D9A", "#D55E00", "#1B7F79", "#8C564B", "#333333")
# Light shade of each depot's cell.
DEPOT_SHADES: dict[str, str] = {
    "R": "#F8D0D0",
    "G": "#D3EFD3",
    "B": "#D0E0F8",
    "Y": "#FBF3BF",
}
OTHER_DEPOT_SHADE = "#E6E6E6"
# Radius of a passenger or destination circle, in cells.
RADIUS = 0.09
TAXI_COLOUR = "#F0C000"
BLOCKED_COLOUR = "#4D4D4D"
# The side of a cell a wall atom names, as ((x0, y0), (x1, y1)) offsets from the cell's
# top-left corner. Rows grow downwards, as in the layout text.
WALL_SIDES: dict[str, tuple[Cell, Cell]] = {
    "north": ((0, 0), (1, 0)),
    "south": ((0, 1), (1, 1)),
    "west": ((0, 0), (0, 1)),
    "east": ((1, 0), (1, 1)),
}


@dataclass(frozen=True)
class TaxiPicture:
    """What a Taxi ground state holds, as plain data ready to draw.

    Attributes:
        height, width: Size of the grid in cells.
        free: Cells the taxi can stand on; every other cell is blocked.
        walls: (cell, direction) of every wall atom.
        taxi: Cell of the taxi, or None when the state has none.
        waiting: Passenger -> the cell it stands in (not carried).
        carried: Passengers inside the taxi.
        destinations: Passenger -> its destination cell.
        delivered: Passengers already delivered.
        passengers: Every passenger of the state, in name order.
    """

    height: int
    width: int
    free: frozenset[Cell]
    walls: frozenset[tuple[Cell, str]]
    taxi: Cell | None
    waiting: tuple[tuple[str, Cell], ...]
    carried: tuple[str, ...]
    destinations: tuple[tuple[str, Cell], ...]
    delivered: frozenset[str]
    passengers: tuple[str, ...]


def cell_of(location: str) -> Cell:
    """(row, column) of a location name such as ``l_7_5``."""
    _, row, column = location.split("_")
    return int(row), int(column)


def picture_of(state: State) -> TaxiPicture:
    """Read a Taxi ground state into the plain data the drawing needs."""
    free = frozenset(cell_of(name) for name in state.objects_of_type("location"))
    if not free:
        raise ValueError("the state has no location objects, so there is no grid to draw")
    passengers = tuple(sorted(state.objects_of_type("passenger")))
    known = set(passengers)
    taxi: Cell | None = None
    waiting: dict[str, Cell] = {}
    for atom in state.atoms_with("at"):
        thing, location = atom.args
        if thing in known:
            waiting[thing] = cell_of(location)
        else:
            # The only other thing with a place is the taxi.
            taxi = cell_of(location)
    return TaxiPicture(
        height=max(r for r, _ in free) + 1,
        width=max(c for _, c in free) + 1,
        free=free,
        walls=frozenset((cell_of(a.args[0]), a.args[1]) for a in state.atoms_with("wall")),
        taxi=taxi,
        waiting=tuple(sorted(waiting.items())),
        carried=tuple(sorted(a.args[0] for a in state.atoms_with("in"))),
        destinations=tuple(
            sorted((a.args[0], cell_of(a.args[1])) for a in state.atoms_with("dest"))
        ),
        delivered=frozenset(a.args[0] for a in state.atoms_with("delivered")),
        passengers=passengers,
    )


def colour_of(passenger: str, passengers: tuple[str, ...]) -> str:
    """The colour of a passenger: fixed by its place in the name order."""
    return PASSENGER_COLOURS[passengers.index(passenger) % len(PASSENGER_COLOURS)]


def _circles(
    ax: Axes,
    centre_y: float,
    left: float,
    right: float,
    labels: list[tuple[str, str]],
    filled: bool,
    marked: frozenset[str],
) -> None:
    """Draw named circles side by side between ``left`` and ``right`` at height ``centre_y``.

    ``labels`` is (passenger, colour) per circle. A filled circle is a passenger, a dashed
    empty one a destination. A circle whose passenger is in ``marked`` gets a heavy black
    edge.
    """
    share = (right - left) / len(labels)
    for i, (name, colour) in enumerate(labels):
        # The circle sits left of the middle of its share, the name right of it; with
        # several in one band the circle moves to the left edge of its share.
        x = left + share * i + (share / 2 - 0.13 if len(labels) == 1 else 0.07)
        heavy = name in marked
        ax.add_patch(
            Circle(
                (x, centre_y), RADIUS, facecolor=colour if filled else "white",
                edgecolor="black" if heavy else colour, linewidth=3.0 if heavy else 1.8,
                linestyle="-" if filled else "--", zorder=5,
            )
        )  # fmt: skip
        ax.text(
            x + RADIUS + 0.04, centre_y, name, ha="left", va="center", fontsize=FONT,
            fontweight="bold", color=colour, zorder=6,
        )  # fmt: skip


def _taxi(ax: Axes, cell: Cell) -> None:
    """Draw a small car in the top-left part of a cell."""
    row, column = cell
    x, y = column + 0.07, row + 0.06
    # The cabin, then the body below it, then two wheels.
    ax.add_patch(
        FancyBboxPatch((x + 0.10, y + 0.02), 0.22, 0.12, boxstyle="round,pad=0.015",
                       facecolor="#DDEBF7", zorder=4, edgecolor="black", linewidth=1.5)
    )  # fmt: skip
    ax.add_patch(
        FancyBboxPatch((x + 0.02, y + 0.12), 0.40, 0.11, boxstyle="round,pad=0.02",
                       facecolor=TAXI_COLOUR, zorder=5, edgecolor="black", linewidth=1.5)
    )  # fmt: skip
    for wheel in (x + 0.11, x + 0.33):
        ax.add_patch(Circle((wheel, y + 0.25), 0.045, facecolor="black", zorder=6))


def draw_taxi_state(
    ax: Axes,
    state: State,
    title: str = "",
    marked: Iterable[str] = (),
    depots: Mapping[str, Cell] | None = None,
) -> TaxiPicture:
    """Draw one Taxi ground state on ``ax`` and return what was drawn.

    Args:
        ax: The axes to draw on.
        state: The ground state.
        title: Text above the grid.
        marked: Passengers whose circles get a heavy black edge (to point at what differs
            between two ground states).
        depots: Depot letter -> its cell (of the layout; a ground state does not hold
            them). Each depot's cell is shaded in its colour.

    Returns:
        The plain data read from the state (useful for a caption or a check).
    """
    picture = picture_of(state)
    heavy = frozenset(marked)
    shade_of = {cell: letter for letter, cell in (depots or {}).items()}
    # Cells: white when free (a depot's cell in its shade), dark when blocked.
    for row in range(picture.height):
        for column in range(picture.width):
            colour = "white" if (row, column) in picture.free else BLOCKED_COLOUR
            letter = shade_of.get((row, column))
            if letter is not None:
                colour = DEPOT_SHADES.get(letter, OTHER_DEPOT_SHADE)
            ax.add_patch(
                Rectangle(
                    (column, row), 1, 1, facecolor=colour,
                    edgecolor="#B0B0B0", linewidth=0.8, zorder=1,
                )
            )  # fmt: skip
    # Walls: a thick line on the side of the cell the atom names.
    for (row, column), direction in picture.walls:
        (x0, y0), (x1, y1) = WALL_SIDES[direction]
        ax.plot(
            [column + x0, column + x1], [row + y0, row + y1],
            color="black", linewidth=4, solid_capstyle="round", zorder=3,
        )  # fmt: skip
    colours = {p: colour_of(p, picture.passengers) for p in picture.passengers}
    # Top band: the taxi, with the passengers it carries as circles to its right.
    if picture.taxi is not None:
        row, column = picture.taxi
        _taxi(ax, picture.taxi)
        if picture.carried:
            inside = [(p, colours[p]) for p in picture.carried]
            _circles(ax, row + 0.2, column + 0.52, column + 1.04, inside, True, heavy)
    # Middle band: passengers standing in a cell. Bottom band: destinations in a cell.
    standing: dict[Cell, list[tuple[str, str]]] = {}
    for passenger, cell in picture.waiting:
        standing.setdefault(cell, []).append((passenger, colours[passenger]))
    targets: dict[Cell, list[tuple[str, str]]] = {}
    for passenger, cell in picture.destinations:
        targets.setdefault(cell, []).append((passenger, colours[passenger]))
    for (row, column), labels in standing.items():
        _circles(ax, row + 0.52, column, column + 1.0, labels, True, heavy)
        # A delivered passenger gets a tick beside its circle.
        for i, (name, _) in enumerate(labels):
            if name in picture.delivered:
                x = column + (i + 0.5) / len(labels) + 0.36
                ax.text(x, row + 0.52, "\u2713", ha="center", va="center", fontsize=FONT,
                        fontweight="bold", zorder=6)  # fmt: skip
    for (row, column), labels in targets.items():
        _circles(ax, row + 0.84, column, column + 1.0, labels, False, heavy)
    # Row and column numbers; row 0 at the top, as in the layout text.
    ax.set_xlim(-0.05, picture.width + 0.05)
    ax.set_ylim(picture.height + 0.05, -0.05)
    ax.set_aspect("equal")
    ax.set_xticks([c + 0.5 for c in range(picture.width)], [str(c) for c in range(picture.width)])
    ax.set_yticks([r + 0.5 for r in range(picture.height)], [str(r) for r in range(picture.height)])
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("column", fontsize=FONT)
    ax.set_ylabel("row", fontsize=FONT)
    ax.tick_params(labelsize=FONT, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=FONT + 2, pad=14)
    return picture
