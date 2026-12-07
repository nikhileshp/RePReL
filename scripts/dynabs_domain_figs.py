"""Start-state pictures of the Experiment 1 domains, for a "Domains" slide. No run is made.

Each picture is one ground state from the domain's own ``reset``, drawn with the renderer
the earlier figures use, with no annotation (no subtask marks, no red boxes, no title),
800 x 800 pixels:

- Grabber: ``draw_line`` (``scripts/dynabs_plots_grabber.py``);
- Switches: ``draw_switches`` (``scripts/dynabs_dbn_draw.py``), the first seed whose start
  has exactly one locked switch;
- Taxi, 2 passengers: ``draw_taxi_state`` (``reprel/dynabs/render.py``), depots shaded;
- Office World and Box World: ``reprel/dynabs/render_grid.py``, the domains as Experiment 1
  builds them (``reprel/dynabs/office.py``).

Usage:
    uv run python scripts/dynabs_domain_figs.py [--out results/dynabs/exp1/figs/domains]
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from dynabs_dbn_draw import draw_switches  # noqa: E402
from dynabs_plots_grabber import draw_line  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

from reprel.core.state import State  # noqa: E402
from reprel.domains.taxi import TaxiDomain  # noqa: E402
from reprel.dynabs.office import boxworld_problem, office_problem  # noqa: E402
from reprel.dynabs.render import draw_taxi_state  # noqa: E402
from reprel.dynabs.render_grid import draw_boxworld_state, draw_office_state  # noqa: E402
from reprel.logging.runlog import note, run_log  # noqa: E402
from tests.synthetic_domains import Grabber, Switches  # noqa: E402

SIDE_INCHES, DPI = 8.0, 100
GRABBER_SEED, TAXI_SEED, OFFICE_SEED, BOX_SEED = 0, 0, 0, 0


def atoms_of(state: State) -> list[str]:
    """The state's atoms as text, e.g. ``at(hand,x2)``."""
    return sorted(f"{a.pred}({','.join(a.args)})" for a in state.atoms)


def one_locked_seed(domain: Switches, limit: int = 1000) -> tuple[int, State]:
    """The first seed whose start state has exactly one locked switch."""
    for seed in range(limit):
        state = domain.reset(np.random.default_rng(seed))
        if len(state.atoms_with("locked")) == 1:
            return seed, state
    raise RuntimeError(f"no seed below {limit} gives exactly one locked switch")


def save(out: Path, name: str, draw: Callable[[Axes], None]) -> Path:
    """Draw on one square axes and write ``<out>/<name>.png`` at 800 x 800 pixels."""
    fig, ax = plt.subplots(figsize=(SIDE_INCHES, SIDE_INCHES), dpi=DPI)
    draw(ax)
    fig.tight_layout()
    path = out / f"{name}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    note(f"wrote {path}")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/dynabs/exp1/figs/domains"))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    with run_log("dynabs_domain_figs", args.out, argv):
        grabber = Grabber().reset(np.random.default_rng(GRABBER_SEED))
        note(f"grabber seed={GRABBER_SEED} atoms={atoms_of(grabber)}")
        save(args.out, "grabber_start", lambda ax: draw_line(ax, atoms_of(grabber), ""))

        seed, switches = one_locked_seed(Switches())
        note(f"switches seed={seed} atoms={atoms_of(switches)}")
        save(args.out, "switches_start", lambda ax: draw_switches(ax, atoms_of(switches), ""))

        taxi_domain = TaxiDomain(num_passengers=2, layout="eight", distinct_pickups=True)
        taxi = taxi_domain.reset(np.random.default_rng(TAXI_SEED))
        dynamic = [a for a in atoms_of(taxi) if not a.startswith("wall(")]
        note(f"taxi seed={TAXI_SEED} atoms={dynamic}")
        depots = dict(taxi_domain.grid.depots)
        save(args.out, "taxi_p2_start", lambda ax: draw_taxi_state(ax, taxi, depots=depots))

        office = office_problem().domain.reset(np.random.default_rng(OFFICE_SEED))
        agent = [a for a in atoms_of(office) if a.startswith("at(agent")]
        note(f"office seed={OFFICE_SEED} atoms={agent}")
        save(args.out, "office_start", lambda ax: draw_office_state(ax, office))

        box = boxworld_problem().domain.reset(np.random.default_rng(BOX_SEED))
        placed = [a for a in atoms_of(box) if a.startswith(("at(", "inside(", "own("))]
        note(f"boxworld seed={BOX_SEED} atoms={placed}")
        save(args.out, "boxworld_start", lambda ax: draw_boxworld_state(ax, box))
    return 0


if __name__ == "__main__":
    sys.exit(main())
