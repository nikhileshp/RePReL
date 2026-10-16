from typing import Any, ClassVar

import numpy as np

from reprel.core.atoms import Atom, Literal
from reprel.core.domain import Domain, Goal, Transition
from reprel.core.state import State
from reprel.logging.transitions import TransitionRecord
from reprel.planning.operators import OperatorSpec
from reprel.structure.learn import StructureResult, learn_structure
from reprel.structure.rules import REWARD, Context, Rule
from tests.chain import SIGNATURE, chain_action_atom, chain_records, chain_state


class ChainDomain(Domain):
    """Shell around the corridor helpers: only ``action_atom`` and ``predicates`` are used."""

    name: ClassVar[str] = "chain"
    types: ClassVar[dict[str, Any]] = {"agent": None, "key": None, "cell": None, "dir": None}
    predicates: ClassVar[dict[str, tuple[str, ...]]] = SIGNATURE
    actions: ClassVar[tuple[str, ...]] = ("east", "west", "pick")
    max_steps = 10

    def reset(self, rng: np.random.Generator) -> State:  # pragma: no cover - not used
        raise NotImplementedError

    def step(self, state: State, action: str, rng: np.random.Generator) -> Transition:
        raise NotImplementedError  # pragma: no cover

    def goal(self, state: State) -> Goal:  # pragma: no cover
        raise NotImplementedError

    def is_success(self, state: State) -> bool:  # pragma: no cover
        raise NotImplementedError

    def action_atom(self, action: str) -> Atom:
        return chain_action_atom(action)


GET = OperatorSpec(
    name="get",
    params=(("K", "key"),),
    preconditions=(),
    add=(Atom("hold", ("K",)),),
    delete=(),
    termination=(Literal(Atom("hold", ("K",))),),
)

MOVE = Context("get", Atom("move", ("Dir1",)))
PICK = Context("get", Atom("pick", ()))
AGENT_AT = Atom("at", ("a", "_"))


def learn(records: list[TransitionRecord] | None = None) -> StructureResult:
    return learn_structure(records or chain_records(), ChainDomain(), [GET])


def _shapes(rules: tuple[Rule, ...]) -> set[frozenset[str]]:
    return {frozenset(str(lit) for lit in r.preconditions) for r in rules}


def test_move_rules_explain_only_the_non_default_label() -> None:
    # Moving is the most common outcome, so it is the default and needs no rule; the blocked
    # case is explained by the wall at the agent's cell.
    rules = learn().rules[MOVE][AGENT_AT]
    assert _shapes(rules) == {frozenset({"at(a,Cell1)", "wall(Cell1,Dir1)"})}
    assert {r.label for r in rules} == {frozenset()}
    assert not any(r.conflict for r in rules)


def test_pick_rule_needs_agent_and_key_colocated() -> None:
    rules = learn().rules[PICK][Atom("hold", ("K",))]
    picked = next(r for r in rules if r.label)
    assert set(map(str, picked.preconditions)) == {"at(a,Cell1)", "at(K,Cell1)"}


def test_reward_is_learned_as_a_target() -> None:
    result = learn()
    assert {r.label for r in result.rules[MOVE][REWARD]} == {-3.0}  # -1.0 is the default
    assert {r.label for r in result.rules[PICK][REWARD]} == {4.0}  # -1.0 is the default


def test_unchanged_predicate_produces_no_target() -> None:
    for targets in learn().rules.values():
        assert not any(isinstance(t, Atom) and t.pred == "wall" for t in targets)


def test_duplicate_transitions_are_counted_once() -> None:
    records = chain_records()
    assert learn(records + records).examples == len(records)


def test_undeterminable_label_is_kept_as_conflict() -> None:
    s = chain_state("c0", "c1")
    moved = chain_state("c1", "c1")
    good = TransitionRecord(0, 0, "get", ("k",), s, "east", -1.0, False, moved, False)
    bad = TransitionRecord(1, 0, "get", ("k",), s, "east", -1.0, False, s, False)
    result = learn([good, bad])
    rules = result.rules[MOVE][AGENT_AT]
    assert result.conflicts >= 1 and any(r.conflict for r in rules)


def test_conflict_rule_keeps_only_literals_that_change_its_coverage() -> None:
    # Both records come from the same state, so no literal separates them: the conflict rule
    # should be reduced to the empty precondition rather than the whole neighbourhood.
    s = chain_state("c0", "c1")
    moved = chain_state("c1", "c1")
    good = TransitionRecord(0, 0, "get", ("k",), s, "east", -1.0, False, moved, False)
    bad = TransitionRecord(1, 0, "get", ("k",), s, "east", -1.0, False, s, False)
    rules = learn([good, bad]).rules[MOVE][AGENT_AT]
    conflict = next(r for r in rules if r.conflict)
    assert conflict.preconditions == ()


def test_min_purity_absorbs_rare_deviations_as_noise() -> None:
    # One stray record contradicts a moved example; exact learning flags a conflict and the
    # tolerant learner keeps the ordinary wall rule and explains nothing else.
    s = chain_state("c0", "c1")
    stray = TransitionRecord(9, 0, "get", ("k",), s, "east", -1.0, False, s, False)
    records = chain_records() + [stray]
    exact = learn_structure(records, ChainDomain(), [GET])
    assert exact.conflicts >= 1
    tolerant = learn_structure(records, ChainDomain(), [GET], min_purity=0.8)
    assert tolerant.conflicts == 0
    assert _shapes(tolerant.rules[MOVE][AGENT_AT]) == {
        frozenset({"at(a,Cell1)", "wall(Cell1,Dir1)"})
    }
