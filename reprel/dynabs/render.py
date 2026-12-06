"""Draw a Taxi ground state as a grid picture.

Everything is read from the state itself: the cells from its location objects (a cell
with no location object is a blocked cell), the walls from its ``wall(cell, direction)``
atoms, the taxi and the waiting passengers from ``at``, the carried ones from ``in``, the
destinations from ``dest`` and the delivered ones from ``delivered``. Nothing here needs
the domain object or the layout text, so a ground state stored in a log can be drawn.

A cell is split into three bands, top to bottom: the taxi (with the passengers it
carries), the passengers standing in the cell (a filled box with the name), and the
destinations that lie in the cell (a dashed empty box with the passenger's name).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch, Rectangle

from reprel.core.state import State

Cell = tuple[int, int]

# Smallest font size of anything drawn (points).
FONT = 14
# One colour per passenger, in name order (Okabe-Ito: readable with colour blindness).
PASSENGER_COLOURS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9")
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


def _boxes(
    ax: Axes,
    cell: Cell,
    band: int,
    labels: list[tuple[str, str]],
    filled: bool,
    marked: frozenset[str],
) -> None:
    """Draw the name boxes of one band of a cell, side by side.

    ``labels`` is (text, colour) per box; ``band`` is 1 (passengers standing here) or 2
    (destinations). A filled box is a passenger, a dashed empty one a destination. A box
    whose text is in ``marked`` gets a heavy black edge.
    """
    row, column = cell
    share = 1.0 / len(labels)
    for i, (text, colour) in enumerate(labels):
        x = column + share * (i + 0.5)
        y = row + (band + 0.5) / 3.0
        heavy = text.split()[0] in marked
        ax.text(
            x, y, text, ha="center", va="center", fontsize=FONT, fontweight="bold",
            color="white" if filled else colour, zorder=5,
            bbox={
                "boxstyle": "round,pad=0.18", "facecolor": colour if filled else "white",
                "edgecolor": "black" if heavy else colour,
                "linewidth": 3.0 if heavy else 1.8,
                "linestyle": "-" if filled else "--",
            },
        )  # fmt: skip


def draw_taxi_state(
    ax: Axes, state: State, title: str = "", marked: Iterable[str] = ()
) -> TaxiPicture:
    """Draw one Taxi ground state on ``ax`` and return what was drawn.

    Args:
        ax: The axes to draw on.
        state: The ground state.
        title: Text above the grid.
        marked: Passengers whose boxes get a heavy black edge (to point at what differs
            between two ground states).

    Returns:
        The plain data read from the state (useful for a caption or a check).
    """
    picture = picture_of(state)
    heavy = frozenset(marked)
    # Cells: white when free, dark when blocked, with a thin line around each.
    for row in range(picture.height):
        for column in range(picture.width):
            free = (row, column) in picture.free
            ax.add_patch(
                Rectangle(
                    (column, row), 1, 1, facecolor="white" if free else BLOCKED_COLOUR,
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
    # Top band: the taxi, with the passengers it carries named inside.
    if picture.taxi is not None:
        row, column = picture.taxi
        ax.add_patch(
            FancyBboxPatch(
                (column + 0.06, row + 0.05), 0.88, 0.26, boxstyle="round,pad=0.02",
                facecolor=TAXI_COLOUR, edgecolor="black", linewidth=1.5, zorder=4,
            )
        )  # fmt: skip
        inside = " + " + ",".join(picture.carried) if picture.carried else ""
        ax.text(
            column + 0.5, row + 0.18, "taxi" + inside, ha="center", va="center",
            fontsize=FONT, fontweight="bold", zorder=5,
        )  # fmt: skip
    # Middle band: passengers standing in a cell. Bottom band: destinations in a cell.
    standing: dict[Cell, list[tuple[str, str]]] = {}
    for passenger, cell in picture.waiting:
        done = " ✓" if passenger in picture.delivered else ""
        standing.setdefault(cell, []).append(
            (passenger + done, colour_of(passenger, picture.passengers))
        )
    targets: dict[Cell, list[tuple[str, str]]] = {}
    for passenger, cell in picture.destinations:
        targets.setdefault(cell, []).append((passenger, colour_of(passenger, picture.passengers)))
    for cell, labels in standing.items():
        _boxes(ax, cell, 1, labels, filled=True, marked=heavy)
    for cell, labels in targets.items():
        _boxes(ax, cell, 2, labels, filled=False, marked=heavy)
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
