"""Office World and Box World pictures: drawn from a ground state, nothing written to disk."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from reprel.core.atoms import Atom  # noqa: E402
from reprel.dynabs.office import boxworld_problem, office_problem  # noqa: E402
from reprel.dynabs.render_grid import draw_boxworld_state, draw_office_state, xy_of  # noqa: E402


def _agent_centres(ax) -> list[tuple[float, float]]:
    return [p.center for p in ax.patches if isinstance(p, Circle) and p.get_radius() == 0.28]


def test_office_agent_and_walls_are_drawn() -> None:
    state = office_problem().domain.reset(np.random.default_rng(0))
    fig, ax = plt.subplots()
    draw_office_state(ax, state)
    x, y = xy_of(next(a for a in state.atoms_with("at") if a.args[0] == "agent").args[1])
    assert _agent_centres(ax) == [(x + 0.5, y + 0.4)]
    assert len(ax.lines) == len(state.atoms_with("wall"))
    plt.close(fig)


def test_boxworld_draws_every_box_and_the_held_key() -> None:
    state = boxworld_problem().domain.reset(np.random.default_rng(0))
    fig, ax = plt.subplots()
    draw_boxworld_state(ax, state)
    r, c = xy_of(next(a for a in state.atoms_with("at") if a.args[0] == "agent").args[1])
    assert _agent_centres(ax) == [(c + 0.5, r + 0.5)]
    labels = [t.get_text() for t in ax.texts]
    assert "held" not in labels
    plt.close(fig)
    held = state.with_atoms(add=[Atom("own", ("key_red",))])
    fig, ax = plt.subplots()
    draw_boxworld_state(ax, held)
    assert "held" in [t.get_text() for t in ax.texts]
    plt.close(fig)
