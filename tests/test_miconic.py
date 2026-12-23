"""Miconic (GRAPL port, Taxi-style actions): dynamics, start states and the HTN planner."""

from __future__ import annotations

from itertools import permutations, product

import numpy as np
import pytest

from reprel.abstraction.none import NoAbstraction
from reprel.agents import AgentPool, QLearningAgent
from reprel.core.atoms import Atom, Obj
from reprel.core.state import State
from reprel.domains.miconic import MiconicDomain, floor_index
from reprel.domains.miconic_planning import make_miconic_planner
from reprel.execution.executor import RePReLExecutor
from reprel.planning.operators import OperatorInstance
from reprel.problems import make_problem


def make_state(floors: int, lift: int, riders: list[tuple[int, int, str]]) -> State:
    """``riders``: (origin, destination, status) per passenger, status waiting/boarded/served."""
    atoms = {Atom("lift-at", (f"f{lift}",))}
    atoms |= {
        Atom("above", (f"f{i}", f"f{j}")) for i in range(floors) for j in range(i + 1, floors)
    }
    for i, (o, d, status) in enumerate(riders):
        p = f"p{i}"
        atoms.add(Atom("destin", (p, f"f{d}")))
        if status == "waiting":
            atoms.add(Atom("origin", (p, f"f{o}")))
        else:
            atoms.add(Atom(status, (p,)))
    objects = {Obj(f"f{i}", "floor") for i in range(floors)}
    objects |= {Obj(f"p{i}", "passenger") for i in range(len(riders))}
    return State(frozenset(atoms), frozenset(objects))


# ----------------------------------------------------------------------------- domain
def test_actions_are_taxi_style() -> None:
    assert MiconicDomain.actions == ("up", "down", "board", "depart")
    assert MiconicDomain(floors=3).actions == MiconicDomain(floors=20, passengers=24).actions


@pytest.mark.parametrize(("floors", "passengers"), [(2, 1), (4, 3), (20, 24)])
def test_reset_follows_grapl(floors: int, passengers: int) -> None:
    dom = MiconicDomain(floors=floors, passengers=passengers)
    rng = np.random.default_rng(0)
    for _ in range(30):
        s = dom.reset(rng)
        assert dom.lift_floor(s) == "f0"
        assert len(s.atoms_with("above")) == floors * (floors - 1) // 2
        assert not s.atoms_with("boarded") and not s.atoms_with("served")
        for p in s.objects_of_type("passenger"):
            (o,) = [a.args[1] for a in s.atoms_with("origin") if a.args[0] == p]
            (d,) = [a.args[1] for a in s.atoms_with("destin") if a.args[0] == p]
            assert o != d


def test_dynamics_and_rewards() -> None:
    dom = MiconicDomain(floors=3, passengers=2)
    rng = np.random.default_rng(0)
    # p0 waits at f0 for f2; p1 waits at f0 for f1. The lift is at f0.
    s = make_state(3, 0, [(0, 2, "waiting"), (0, 1, "waiting")])
    t = dom.step(s, "down", rng)  # bottom floor: no move, no penalty
    assert t.next_state == s and t.reward == pytest.approx(-0.1) and not t.info["illegal"]
    t = dom.step(s, "depart", rng)  # nobody aboard
    assert t.next_state == s and t.reward == pytest.approx(-1.1) and t.info["illegal"]
    t = dom.step(s, "board", rng)  # lowest-numbered waiting passenger boards
    assert t.next_state.holds(Atom("boarded", ("p0",))) and t.reward == pytest.approx(9.9)
    assert not t.next_state.holds(Atom("origin", ("p0", "f0")))
    s1 = t.next_state
    t = dom.step(s1, "board", rng)  # capacity 1
    assert t.next_state == s1 and t.info["illegal"]
    t = dom.step(s1, "depart", rng)  # not p0's destination
    assert t.next_state == s1 and t.info["illegal"]
    s2 = dom.step(dom.step(s1, "up", rng).next_state, "up", rng).next_state
    assert dom.lift_floor(s2) == "f2"
    assert dom.step(s2, "up", rng).next_state == s2  # top floor
    t = dom.step(s2, "depart", rng)
    assert t.next_state.holds(Atom("served", ("p0",))) and t.reward == pytest.approx(19.9)
    assert not t.done
    s3 = t.next_state
    for a in ("down", "down", "board", "up"):
        s3 = dom.step(s3, a, rng).next_state
    t = dom.step(s3, "depart", rng)
    assert t.done and t.info["success"]


# ----------------------------------------------------------------------------- planner
def primitives(dom: MiconicDomain, state: State, op: OperatorInstance) -> list[str]:
    """Drive to the operator's floor one floor at a time, then board or depart."""
    p = op.args[0]
    pred = "origin" if op.name == "board" else "destin"
    (target,) = [a.args[1] for a in state.atoms_with(pred) if a.args[0] == p]
    delta = floor_index(target) - floor_index(dom.lift_floor(state))
    moves = ["up"] * delta if delta > 0 else ["down"] * -delta
    return [*moves, op.name]


def run_plan(dom: MiconicDomain, state: State) -> State:
    """Plan, carry out every operator with primitives, and check it at every step."""
    plan = make_miconic_planner().plan(state, dom.goal(state))
    sig = dom.predicates
    rng = np.random.default_rng(0)
    for op in plan:
        start = state
        for a in primitives(dom, state, op):
            # The precondition holds all the way: else the executor fails a correct subtask.
            assert op.precondition_holds(state, signature=sig), (op, state.to_strings())
            t = dom.step(state, a, rng)
            assert not t.info["illegal"], (op, a)
            state = t.next_state
        assert op.is_terminated(state, signature=sig)
        assert op.spec.apply(start, op.binding, signature=sig) == state, op
    return state


@pytest.mark.parametrize(("floors", "passengers"), [(2, 1), (3, 2), (4, 2)])
def test_planner_solves_every_state(floors: int, passengers: int) -> None:
    """Every lift floor, every origin/destination and every status (at most one aboard)."""
    dom = MiconicDomain(floors=floors, passengers=passengers)
    pairs = list(permutations(range(floors), 2))
    count = 0
    for lift in range(floors):
        for trips in product(pairs, repeat=passengers):
            for status in product(("waiting", "boarded", "served"), repeat=passengers):
                if status.count("boarded") > 1:
                    continue
                riders = [(o, d, st) for (o, d), st in zip(trips, status, strict=True)]
                assert dom.is_success(run_plan(dom, make_state(floors, lift, riders)))
                count += 1
    assert count > 0


def test_reprel_none_episode_runs() -> None:
    problem = make_problem("miconic", passengers=2, floors=3)
    pool = AgentPool(lambda: QLearningAgent(problem.domain.n_actions, problem.alpha, problem.gamma))
    runner = RePReLExecutor(
        problem.domain, problem.planner, NoAbstraction(), pool, problem.executor
    )
    rng = np.random.default_rng(0)
    for _ in range(5):
        result = runner.run_episode(rng, epsilon=0.5, learn=True)
        assert result.env_steps > 0 and result.planning_failures == 0
    assert set(pool.names) <= {"board", "depart"}
