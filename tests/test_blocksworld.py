"""Blocksworld (GRAPL port): PDDL dynamics, start states, and the HTN planner on every state."""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pytest

from reprel.abstraction.none import NoAbstraction
from reprel.agents import AgentPool, QLearningAgent
from reprel.core.atoms import Atom, Obj
from reprel.core.state import State
from reprel.domains.blocksworld import ARM_EMPTY, MAX_BLOCKS, BlocksworldDomain
from reprel.domains.blocksworld_planning import make_blocksworld_planner
from reprel.execution.executor import RePReLExecutor
from reprel.planning.operators import OperatorInstance
from reprel.problems import make_problem


def make_state(towers: list[list[str]], goal: list[tuple[str, str]], n: int) -> State:
    """Towers listed top block first, plus ``goal-on`` atoms, arm empty."""
    atoms = {ARM_EMPTY} | {Atom("goal-on", g) for g in goal}
    for t in towers:
        atoms.add(Atom("clear", (t[0],)))
        atoms |= {Atom("on", (t[i - 1], t[i])) for i in range(1, len(t))}
        atoms.add(Atom("on-table", (t[-1],)))
    return State(frozenset(atoms), frozenset(Obj(f"b{i}", "block") for i in range(n)))


def arrangements(blocks: list[str]) -> list[list[list[str]]]:
    """Every way to stack ``blocks`` into towers (sets of ordered lists, each listed once)."""
    if not blocks:
        return [[]]
    first, rest = blocks[0], blocks[1:]
    out = []
    for arr in arrangements(rest):
        out.append([[first], *arr])  # ``first`` alone on the table
        for i, tower in enumerate(arr):  # or inserted anywhere in an existing tower
            for pos in range(len(tower) + 1):
                new = [*tower[:pos], first, *tower[pos:]]
                out.append([*arr[:i], new, *arr[i + 1 :]])
    return out


def position(state: State, block: str) -> str:
    for a in state.atoms_with("on"):
        if a.args[0] == block:
            return a.args[1]
    return "table"


def primitives(state: State, op: OperatorInstance) -> list[str]:
    """The two PDDL actions that carry out ``op`` from ``state``."""
    x, dest = op.args[0], op.args[-1]
    below = position(state, x)
    take = f"pickup_{x}" if below == "table" else f"unstack_{x}_{below}"
    put = f"putdown_{x}" if op.name == "move_to_table" else f"stack_{x}_{dest}"
    return [take, put]


# ----------------------------------------------------------------------------- domain
def test_action_list_is_fixed_for_ten_blocks() -> None:
    acts = BlocksworldDomain.actions
    assert len(acts) == len(set(acts)) == 2 * MAX_BLOCKS + 2 * MAX_BLOCKS * (MAX_BLOCKS - 1)
    assert BlocksworldDomain(blocks=3).actions == BlocksworldDomain(blocks=7).actions
    assert acts[0] == "pickup_b0" and "stack_b1_b0" in acts and "unstack_b9_b8" in acts


@pytest.mark.parametrize("goal", ["on_a_b", "on_all"])
@pytest.mark.parametrize("n", [2, 3, 5, 10])
def test_reset_gives_valid_unsolved_starts(goal: str, n: int) -> None:
    dom = BlocksworldDomain(blocks=n, goal=goal)
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = dom.reset(rng)
        assert s.holds(ARM_EMPTY) and not s.atoms_with("holding")
        for b in dom.blocks:  # every block in exactly one place
            places = sum(a.args[0] == b for a in s.atoms_with("on")) + s.holds(
                Atom("on-table", (b,))
            )
            assert places == 1
            assert s.holds(Atom("clear", (b,))) == (
                not any(a.args[1] == b for a in s.atoms_with("on"))
            )
        goals = s.atoms_with("goal-on")
        assert len(goals) == (1 if goal == "on_a_b" else n - 1)
        if goal == "on_all":  # one tower: every block above at most one, below at most one
            assert len({a.args[0] for a in goals}) == len({a.args[1] for a in goals}) == n - 1
        assert not dom.is_success(s)


def test_pddl_effects_and_invalid_actions() -> None:
    dom = BlocksworldDomain(blocks=3)
    rng = np.random.default_rng(0)
    s = make_state([["b0", "b1"], ["b2"]], [("b2", "b1")], 3)
    t = dom.step(s, "unstack_b0_b1", rng)
    assert t.next_state.holds(Atom("holding", ("b0",)))
    assert t.next_state.holds(Atom("clear", ("b1",)))
    assert not t.next_state.holds(ARM_EMPTY) and not t.next_state.holds(Atom("on", ("b0", "b1")))
    assert t.reward == pytest.approx(-0.1) and not t.info["invalid"]
    s2 = dom.step(t.next_state, "putdown_b0", rng).next_state
    s3 = dom.step(s2, "pickup_b2", rng).next_state
    done = dom.step(s3, "stack_b2_b1", rng)
    assert done.done and done.info["success"] and done.reward == pytest.approx(-0.1 + 10.0)
    assert done.next_state.holds(Atom("on", ("b2", "b1"))) and done.next_state.holds(ARM_EMPTY)
    # A failed precondition and an absent block both leave the state as it is.
    for bad in ("pickup_b1", "stack_b2_b0", "putdown_b2", "pickup_b7"):
        tr = dom.step(s, bad, rng)
        assert tr.next_state == s and tr.info["invalid"] and tr.reward == pytest.approx(-1.1)


# ----------------------------------------------------------------------------- planner
def run_plan(dom: BlocksworldDomain, state: State) -> State:
    """Plan, carry out every operator with its two PDDL actions, and check each one."""
    planner = make_blocksworld_planner()
    rng = np.random.default_rng(0)
    plan = planner.plan(state, dom.goal(state))
    sig = dom.predicates
    for op in plan:
        assert op.precondition_holds(state, signature=sig), (op, state.to_strings())
        take, put = primitives(state, op)
        mid = dom.step(state, take, rng)
        assert not mid.info["invalid"], (op, take)
        # Halfway through (block in hand) the precondition must still hold: else the executor
        # would fail a correct subtask.
        assert op.precondition_holds(mid.next_state, signature=sig), (op, take)
        end = dom.step(mid.next_state, put, rng)
        assert not end.info["invalid"] and op.is_terminated(end.next_state, signature=sig)
        # The planner's own model of the operator agrees with the simulator.
        assert op.spec.apply(state, op.binding, signature=sig) == end.next_state, op
        state = end.next_state
    return state


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_planner_solves_every_on_a_b_start(n: int) -> None:
    dom = BlocksworldDomain(blocks=n, goal="on_a_b")
    blocks = list(dom.blocks)
    for towers in arrangements(blocks):
        for a, b in permutations(blocks, 2):
            s = make_state(towers, [(a, b)], n)
            assert dom.is_success(run_plan(dom, s))


@pytest.mark.parametrize("n", [2, 3, 4])
def test_planner_solves_every_on_all_start(n: int) -> None:
    dom = BlocksworldDomain(blocks=n, goal="on_all")
    blocks = list(dom.blocks)
    for towers in arrangements(blocks):
        for order in permutations(blocks):
            goal = [(order[i - 1], order[i]) for i in range(1, n)]
            s = make_state(towers, goal, n)
            assert dom.is_success(run_plan(dom, s))


def test_planner_starts_with_put_down_when_holding() -> None:
    dom = BlocksworldDomain(blocks=3, goal="on_all")
    rng = np.random.default_rng(0)
    s = make_state([["b0", "b1"], ["b2"]], [("b0", "b2"), ("b2", "b1")], 3)
    s = dom.step(s, "unstack_b0_b1", rng).next_state
    plan = make_blocksworld_planner().plan(s, dom.goal(s))
    assert str(plan[0]) == "put_down(b0)"
    s = dom.step(s, "putdown_b0", rng).next_state
    assert plan[0].is_terminated(s, signature=dom.predicates)
    assert dom.is_success(run_plan(dom, s))


def test_arrangement_counts() -> None:
    # Sanity check of the enumerator: 1, 3, 13, 73, 501 arrangements of 1-5 blocks.
    assert [len(arrangements([f"b{i}" for i in range(k)])) for k in range(1, 6)] == [
        1,
        3,
        13,
        73,
        501,
    ]


# ----------------------------------------------------------------------------- learning
@pytest.mark.parametrize("variant", ["", "on_a_b"])
def test_reprel_none_episode_runs(variant: str) -> None:
    problem = make_problem("blocksworld", blocks=3, variant=variant)
    pool = AgentPool(lambda: QLearningAgent(problem.domain.n_actions, problem.alpha, problem.gamma))
    runner = RePReLExecutor(
        problem.domain, problem.planner, NoAbstraction(), pool, problem.executor
    )
    rng = np.random.default_rng(0)
    for _ in range(5):
        result = runner.run_episode(rng, epsilon=0.5, learn=True)
        assert result.env_steps > 0 and result.planning_failures == 0
    assert set(pool.names) <= {"move_to_table", "move_from_table", "move_block", "put_down"}
