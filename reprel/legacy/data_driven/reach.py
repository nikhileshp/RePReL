"""Which states can a log from ``reset`` visit? Found by stepping only.

The search starts from the start states of the domain and applies every action, again and
again, until no new state appears. It never puts the simulator into a state it did not reach
by stepping. The start states of Taxi are listed here from the rules of ``TaxiDomain.reset``;
``check_reset_states`` compares that list with states drawn from ``reset`` itself.
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import permutations, product

import numpy as np

from reprel.core.atoms import Atom
from reprel.core.domain import Domain
from reprel.core.state import State
from reprel.domains.taxi import TAXI, TaxiDomain, loc_name, passenger_name


def taxi_reset_states(domain: TaxiDomain) -> list[State]:
    """Every state ``TaxiDomain.reset`` can return, each once."""
    depots = [loc_name(domain.grid.depots[k]) for k in sorted(domain.grid.depots)]
    cells = sorted(loc_name(c) for c in domain.grid.free_cells if loc_name(c) not in depots)
    n = domain.cfg.num_passengers
    if domain.cfg.distinct_pickups:
        pickups: Iterable[tuple[str, ...]] = permutations(depots, n)
    else:
        pickups = product(depots, repeat=n)
    states: list[State] = []
    for picks in pickups:
        # Each passenger's destination is any depot other than its pickup depot.
        for dests in product(*([d for d in depots if d != pick] for pick in picks)):
            atoms = set(domain._static_atoms)
            for i, (pick, dest) in enumerate(zip(picks, dests, strict=True), start=1):
                atoms |= {
                    Atom("at", (passenger_name(i), pick)),
                    Atom("dest", (passenger_name(i), dest)),
                }
            for taxi in cells:
                states.append(State(frozenset(atoms | {Atom("at", (TAXI, taxi))}), domain._objects))
    return states


def check_reset_states(
    domain: Domain, listed: Iterable[State], draws: int, seed: int
) -> tuple[int, int]:
    """Draw from ``reset``: (drawn states not listed, listed states never drawn)."""
    rng = np.random.default_rng(seed)
    expected = set(listed)
    drawn = {domain.reset(rng) for _ in range(draws)}
    return len(drawn - expected), len(expected - drawn)


def reachable(domain: Domain, starts: Iterable[State]) -> dict[State, int]:
    """State -> smallest number of steps from a start state, for every state reached.

    A step that ends the episode leads to no further state: the next episode starts from
    ``reset``. The domain's step limit is not applied; the depth says which states it cuts.
    """
    rng = np.random.default_rng(0)  # never used by a deterministic domain
    depth: dict[State, int] = {}
    frontier: list[State] = []
    for state in starts:
        if state not in depth:
            depth[state] = 0
            frontier.append(state)
    level = 0
    while frontier:
        level += 1
        following: list[State] = []
        for state in frontier:
            for action in domain.actions:
                tr = domain.step(state, action, rng)
                if tr.next_state not in depth:
                    depth[tr.next_state] = level
                    # The state after the last step of an episode is seen but never left.
                    if not tr.done:
                        following.append(tr.next_state)
        frontier = following
    return depth
