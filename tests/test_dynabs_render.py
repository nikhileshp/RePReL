"""The Taxi grid picture and figure A: drawn from a ground state, no stored run needed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

# The experiment scripts are not a package; they import each other by bare name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import dynabs_plots as plots  # noqa: E402

from reprel.core.atoms import Atom  # noqa: E402
from reprel.core.state import State  # noqa: E402
from reprel.data_driven.rows import GroundStep, LiftedRow  # noqa: E402
from reprel.domains.taxi import TaxiDomain  # noqa: E402
from reprel.dynabs.render import (  # noqa: E402
    DEPOT_SHADES,
    FONT,
    RADIUS,
    cell_of,
    draw_taxi_state,
    picture_of,
)
from reprel.dynabs.rows import LiftedActionRows, view_of  # noqa: E402


def a_state(passengers: int = 2) -> tuple[TaxiDomain, State]:
    """A reset state of the layout the experiment uses."""
    domain = TaxiDomain(num_passengers=passengers, layout="eight")
    return domain, domain.reset(np.random.default_rng(0))


def test_picture_reads_everything_from_the_state() -> None:
    domain, state = a_state()
    picture = picture_of(state)
    # The grid, its free cells and its walls are those of the layout.
    assert (picture.height, picture.width) == (domain.grid.height, domain.grid.width)
    assert picture.free == domain.grid.free_cells
    assert len(picture.walls) == len(state.atoms_with("wall"))
    # Taxi, passengers and destinations are where the atoms say.
    taxi = next(a for a in state.atoms_with("at") if a.args[0] == "taxi")
    assert picture.taxi == cell_of(taxi.args[1])
    assert picture.passengers == ("p1", "p2")
    assert {p for p, _ in picture.waiting} == {"p1", "p2"}
    assert dict(picture.destinations) == {
        a.args[0]: cell_of(a.args[1]) for a in state.atoms_with("dest")
    }
    assert picture.carried == () and picture.delivered == frozenset()


def test_carried_and_delivered_passengers() -> None:
    _, state = a_state()
    place = next(a for a in state.atoms_with("at") if a.args[0] == "p1")
    carried = state.with_atoms(add=[Atom("in", ("p1", "taxi"))], remove=[place])
    picture = picture_of(carried)
    assert picture.carried == ("p1",) and "p1" not in dict(picture.waiting)
    done = picture_of(state.with_atoms(add=[Atom("delivered", ("p2",))]))
    assert done.delivered == frozenset({"p2"})


def test_drawing_names_every_passenger_with_large_fonts() -> None:
    _, state = a_state(passengers=3)
    fig, ax = plt.subplots()
    domain, _ = a_state()
    draw_taxi_state(ax, state, title="a state", marked=["p2"], depots=domain.grid.depots)
    texts = [t.get_text() for t in ax.texts]
    # Each passenger is named twice: where it stands and at its destination.
    for name in ("p1", "p2", "p3"):
        assert texts.count(name) == 2
    # Every depot's cell is shaded in its colour; passengers and destinations are circles.
    shades = {
        (int(r.get_y()), int(r.get_x())): to_hex(r.get_facecolor())
        for r in ax.patches
        if isinstance(r, Rectangle)
    }
    for letter, place in domain.grid.depots.items():
        assert shades[place] == DEPOT_SHADES[letter].lower()
    circles = [c for c in ax.patches if isinstance(c, Circle) and c.get_radius() == RADIUS]
    assert len(circles) == 6
    assert all(float(t.get_fontsize()) >= FONT for t in ax.texts)
    assert ax.get_title() == "a state"
    plt.close(fig)


def test_figure_a_from_a_stored_pair(tmp_path: Path) -> None:
    domain, state = a_state()
    # Two ground states with the same place of taxi and p1; only p2 differs.
    taxi = next(a for a in state.atoms_with("at") if a.args[0] == "taxi")
    p2 = next(a for a in state.atoms_with("at") if a.args[0] == "p2")
    first = state.with_atoms(add=[Atom("at", ("p2", taxi.args[1]))], remove=[p2])
    after = first.with_atoms(
        add=[Atom("in", ("p2", "taxi"))], remove=[Atom("at", ("p2", taxi.args[1]))]
    )
    data = {
        "run": "made_up", "log": "round_0", "operator": "pickup", "instance": "p1",
        "taxi": list(cell_of(taxi.args[1])), "passenger": [0, 0],
        "detected_by_the_loop": True, "status": "needs an other-object variable",
        "steps": [
            {"reward": -11.1, "ending": "fails", "episode": 0, "step": 1,
             "before": plots.plain(first), "after": plots.plain(after)},
            {"reward": -0.1, "ending": "continues", "episode": 0, "step": 2,
             "before": plots.plain(state), "after": plots.plain(state)},
        ],
    }  # fmt: skip
    # The plain form survives JSON and gives the same ground state back.
    assert plots.state_of(json.loads(json.dumps(plots.plain(first)))) == first
    assert plots.differing_passengers(first, state, "p1") == ["p2"]
    assert "p2 is picked up" in plots.describe(data["steps"][0], 1, ["p2"])  # type: ignore[index]
    caption = plots.figure_a(data, tmp_path)
    assert "differ only in p2" in caption
    for suffix in ("png", "pdf"):
        assert (tmp_path / f"{plots.NAME_A}.{suffix}").stat().st_size > 0
    plots.write_caption(tmp_path, plots.NAME_A, caption)
    plots.write_caption(tmp_path, plots.NAME_A, caption)
    assert (tmp_path / "captions.md").read_text().count("Figure A") == 1


def test_pick_steps_takes_two_results_of_one_instance() -> None:
    _, state = a_state()
    columns = (plots.TAXI_AT, plots.PASSENGER_AT, "dest(P,Location)")
    here = (("l_7_5",),), (("l_0_0",),)
    table = LiftedActionRows(columns, columns, ("pickup", "north"))
    # (instance, value of the third variable, action, reward, ending) per logged step.
    specs = [
        ("p2", "l_0_7", "pickup", -0.1, "continues"),  # another instance: not used
        ("p1", "l_0_7", "pickup", -0.1, "continues"),  # same code as the row above
        ("p1", "l_7_0", "pickup", -0.1, "continues"),  # one result only on these values
        ("p1", "l_7_5", "north", -0.1, "continues"),  # another action
        ("p1", "l_7_5", "pickup", -0.1, "continues"),
        ("p1", "l_7_5", "pickup", -11.1, "fails"),
        ("p1", "l_7_5", "pickup", 10.9, "succeeds"),  # a third result: left out
    ]
    for step, (who, third, action, reward, ending) in enumerate(specs):
        now = (*here, ((third,),))
        ground = GroundStep(0, step, state, action, state, reward, False)
        row = LiftedRow(0, step, "pickup", (who,), now, action, now, reward, ending, ground)
        table.add(row, True)
    view = view_of(table, table.arrays(), np.ones(len(table), dtype=bool), columns)
    picked = plots.pick_steps(view, "pickup", "p1", here)
    assert [(reward, ending) for reward, ending, _ in picked] == [
        (-11.1, "fails"), (-0.1, "continues"),
    ]  # fmt: skip
    assert [example.step for _, _, example in picked] == [5, 4]
    assert all(example.args == ("p1",) for _, _, example in picked)
    # The step first seen under p2 hides the same-coded step of p1: no pair for p2 alone.
    for instance, wanted in (("p2", here), ("p1", ((("l_0_0",),), (("l_0_0",),)))):
        try:
            plots.pick_steps(view, "pickup", instance, wanted)
        except ValueError:
            continue
        raise AssertionError("expected no pair")
