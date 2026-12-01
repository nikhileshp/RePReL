"""Small made-up domains with known answers, used to test the domain-free core.

``Switches``: one grounded action per object; a hidden variable that matters is planted.
``Grabber``: one ungrounded action that takes the lowest-numbered item in reach.
``Noisy``: ``Switches`` with a random transition, which exact checks must refuse.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, ClassVar

import numpy as np

from reprel.core.atoms import Atom, Literal, Obj
from reprel.core.domain import Action, Domain, Transition
from reprel.core.state import State
from reprel.planning.operators import Goal, OperatorInstance, OperatorSpec
from reprel.planning.planner import Planner


def _lits(*texts: str) -> tuple[Literal, ...]:
    """Parse texts such as ``"not on(S)"`` into literals (atoms that may be negated)."""
    return tuple(Literal.parse(t) for t in texts)


def _atoms(*texts: str) -> tuple[Atom, ...]:
    """Parse texts such as ``"on(S)"`` into atoms."""
    return tuple(Atom.parse(t) for t in texts)


def index_of(name: str) -> int:
    """The number in an object name: ``s2`` -> 2, ``i10`` -> 10. Used to sort by index."""
    # Object names are one letter followed by the index, so the letter is dropped.
    return int(name[1:])


# ---------------------------------------------------------------------------- Switches
@dataclass(frozen=True)
class SwitchesConfig:
    """Settings of ``Switches``: number of switches, episode limit and reward per step."""

    n: int = 3
    max_steps: int = 50
    step_reward: float = -1.0


class Switches(Domain):
    """``flip_<s>`` toggles ``on(s)`` unless the switch is blocked; ``dust_<s>`` toggles ``dusty``.

    Planted answer for ``turn_on(S)``: ``on(S)`` and ``locked(S)`` matter, ``dusty(S)`` and
    everything about other switches do not.
    """

    # Registry name of the domain; adapters and planners are looked up under it.
    name: ClassVar[str] = "switches"
    # One object type with no parent type.
    types: ClassVar[dict[str, str | None]] = {"switch": None}
    # Three boolean properties per switch. ``on`` is the goal, ``locked`` decides whether a
    # flip works (the variable that matters), ``dusty`` affects nothing (the distractor).
    predicates: ClassVar[dict[str, tuple[str, ...]]] = {
        "on": ("switch",),
        "locked": ("switch",),
        "dusty": ("switch",),
    }
    # Every action names its switch (the actions are grounded), so an action can never take
    # effect on an object other than the one it names. The list is fixed for three switches;
    # with fewer switches the actions of the missing ones do nothing.
    actions: ClassVar[tuple[Action, ...]] = (
        "noop", "flip_s1", "flip_s2", "flip_s3", "dust_s1", "dust_s2", "dust_s3",
    )  # fmt: skip
    # Predicates drawn at random at reset, each with the probability that it holds. ``on`` is
    # absent, so every switch starts off.
    random_bits: ClassVar[tuple[tuple[str, float], ...]] = (("locked", 0.3), ("dusty", 0.5))

    def __init__(self, config: SwitchesConfig | None = None, **overrides: Any) -> None:
        """Build the domain from a config, with single settings replaced by keyword."""
        # Keyword arguments win over the config; the config itself is frozen, so a copy is made.
        self.cfg = replace(config or SwitchesConfig(), **overrides)
        # The action list above only exists for up to three switches.
        if not 1 <= self.cfg.n <= 3:
            raise ValueError("n must be 1, 2 or 3")
        # The executor reads the episode limit from the domain.
        self.max_steps = self.cfg.max_steps
        # Object names ``s1`` .. ``sn`` and the typed objects every state carries.
        self.switches = tuple(f"s{i}" for i in range(1, self.cfg.n + 1))
        self._objects = frozenset(Obj(s, "switch") for s in self.switches)

    def reset(self, rng: np.random.Generator) -> State:
        """A random start state: every random bit of every switch drawn independently."""
        atoms: set[Atom] = set()
        # For each switch and each random predicate, add the atom with its probability.
        for s in self.switches:
            for pred, prob in self.random_bits:
                if rng.random() < prob:
                    atoms.add(Atom(pred, (s,)))
        # ``close`` lets a variant repair an invariant before the state is handed out.
        return self.close(State(frozenset(atoms), self._objects))

    def close(self, state: State) -> State:
        """Hook for variants that maintain an invariant between predicates."""
        return state

    def blocked(self, state: State, s: str) -> bool:
        """True if flipping switch ``s`` has no effect in ``state``; variants redefine it."""
        return state.holds(Atom("locked", (s,)))

    def step(self, state: State, action: Action, rng: np.random.Generator) -> Transition:
        """Apply ``action``; deterministic here, ``rng`` is unused."""
        # Reject action names the domain does not have.
        self.validate_action(action)
        # By default nothing changes (``noop``, a blocked flip, or a switch that is absent).
        next_state = state
        # Split ``flip_s2`` into the kind ``flip`` and the target ``s2``.
        kind, _, target = action.partition("_")
        if target in self.switches:
            # A flip toggles ``on`` unless the switch is blocked; a dust always toggles ``dusty``.
            if kind == "flip" and not self.blocked(state, target):
                next_state = _toggle(state, Atom("on", (target,)))
            elif kind == "dust":
                next_state = _toggle(state, Atom("dusty", (target,)))
        # The episode ends when all switches are on. The reward is the same on every step, so
        # for a subtask the differences between states come from termination and next state.
        done = self.is_success(next_state)
        return Transition(next_state, self.cfg.step_reward, done, {"success": done})

    def goal(self, state: State) -> Goal:
        """The task goal handed to the planner: every switch on."""
        return frozenset(Literal(Atom("on", (s,))) for s in self.switches)

    def is_success(self, state: State) -> bool:
        """True if every switch is on."""
        return all(state.holds(Atom("on", (s,))) for s in self.switches)


class SwitchesJoint(Switches):
    """A switch is blocked only when it is both locked and jammed (a joint cause)."""

    name: ClassVar[str] = "switches_joint"
    # The parent's predicates plus ``jammed``.
    predicates: ClassVar[dict[str, tuple[str, ...]]] = {
        **Switches.predicates,
        "jammed": ("switch",),
    }
    # ``locked`` and ``jammed`` are both drawn with probability one half, so all four
    # combinations occur and the tests can check that neither alone explains a blocked flip.
    random_bits: ClassVar[tuple[tuple[str, float], ...]] = (
        ("locked", 0.5), ("jammed", 0.5), ("dusty", 0.5),
    )  # fmt: skip

    def blocked(self, state: State, s: str) -> bool:
        """Blocked only when ``locked(s)`` and ``jammed(s)`` both hold."""
        return state.holds(Atom("locked", (s,))) and state.holds(Atom("jammed", (s,)))


class SwitchesMirror(Switches):
    """``sealed(s)`` always equals ``locked(s)``: two interchangeable variables."""

    name: ClassVar[str] = "switches_mirror"
    # The parent's predicates plus ``sealed``, the copy of ``locked``.
    predicates: ClassVar[dict[str, tuple[str, ...]]] = {
        **Switches.predicates,
        "sealed": ("switch",),
    }

    def close(self, state: State) -> State:
        """Rewrite ``sealed`` so that it holds for exactly the locked switches."""
        # Drop every ``sealed`` atom, then add one for each ``locked`` atom.
        keep = {a for a in state.atoms if a.pred != "sealed"}
        keep |= {Atom("sealed", a.args) for a in keep if a.pred == "locked"}
        return State(frozenset(keep), state.objects)


class Noisy(Switches):
    """``flip`` succeeds with probability one half."""

    name: ClassVar[str] = "noisy"

    def step(self, state: State, action: Action, rng: np.random.Generator) -> Transition:
        """Like ``Switches.step``, but half of the flips are replaced by ``noop``."""
        # This is the only use of ``rng`` in a step: the same state and action can give two
        # different outcomes, which the exact verifier and solver must detect and refuse.
        if action.startswith("flip") and rng.random() < 0.5:
            action = "noop"
        return super().step(state, action, rng)


def _toggle(state: State, atom: Atom) -> State:
    """``state`` with ``atom`` removed if it holds and added if it does not."""
    # States are immutable; ``with_atoms`` returns a new one.
    if state.holds(atom):
        return state.with_atoms(remove=[atom])
    return state.with_atoms(add=[atom])


# The one operator of Switches: turn switch S on. It applies while S is off, is complete
# when S is on, and pays the terminal reward on completion. Uppercase names are variables.
TURN_ON = OperatorSpec(
    name="turn_on",
    params=(("S", "switch"),),
    preconditions=_lits("not on(S)"),
    add=_atoms("on(S)"),
    delete=(),
    termination=_lits("on(S)"),
    terminal_reward=10.0,
)


class SwitchesPlanner(Planner):
    """Turn on the switches that are off, in index order."""

    def __init__(self, terminal_reward: float = 10.0) -> None:
        """Copy ``TURN_ON`` with the requested terminal reward."""
        # The spec is frozen, so the reward is set on a copy.
        self.spec = replace(TURN_ON, terminal_reward=terminal_reward)
        # The attribute every planner exposes: the operators it can put in a plan.
        self.operator_specs = (self.spec,)

    def plan(self, state: State, goal: Goal) -> list[OperatorInstance]:
        """One ``turn_on(s)`` per switch that the goal wants on and that is off."""
        # Each goal literal is ``on(s)``; its first argument is the switch. Sorting by index
        # makes the plan the same for every run.
        off = sorted(
            (lit.atom.args[0] for lit in goal if not state.holds(lit.atom)), key=index_of
        )
        # Bind the operator's variable S to each such switch.
        return [self.spec.instantiate((s,)) for s in off]


# ----------------------------------------------------------------------------- Grabber
# Name of the single hand object.
HAND = "hand"
# Name of the marker, an object that has a position but never moves.
MARKER = "m1"
# The position where held items are stored.
BIN = "x0"
# The five positions of the line, left to right; the bin is the leftmost.
POSITIONS = tuple(f"x{i}" for i in range(5))


@dataclass(frozen=True)
class GrabberConfig:
    """Settings of ``Grabber``.

    ``grab_reward`` and ``store_reward`` are added to ``step_reward`` on a successful grab
    or release, ``illegal_reward`` on one that cannot be done. ``distinct`` forces the items
    to start on different positions, which removes the cases where ``grab`` has a choice.
    """

    n_items: int = 2
    max_steps: int = 60
    step_reward: float = -1.0
    grab_reward: float = 5.0
    store_reward: float = 10.0
    illegal_reward: float = -2.0
    distinct: bool = False

    def __post_init__(self) -> None:
        """Reject item counts the domain was not written for."""
        # Four items is the most that fit on the four non-bin positions when ``distinct``.
        if not 1 <= self.n_items <= 4:
            raise ValueError("n_items must be between 1 and 4")


class Grabber(Domain):
    """A hand on a line of five positions. ``grab`` takes the lowest-numbered item under the
    hand, whichever item the current subtask is about; ``release`` stores the held item at
    the bin. ``at`` is typed ``(object, pos)``: it changes for the hand and for items and
    never for the marker.
    """

    # Registry name of the domain.
    name: ClassVar[str] = "grabber"
    # Four unrelated object types.
    types: ClassVar[dict[str, str | None]] = {
        "hand": None,
        "item": None,
        "marker": None,
        "pos": None,
    }
    # ``at`` takes any object in its first slot (hand, item or marker). This is the broad
    # slot that node generation has to expand over concrete types, and the predicate that is
    # dynamic for some types and static for another.
    predicates: ClassVar[dict[str, tuple[str, ...]]] = {
        "at": ("object", "pos"),
        "held": ("item",),
        "stored": ("item",),
    }
    # No action names an item (the actions are ungrounded): which item ``grab`` takes is
    # decided by the state, so it can be an item the current subtask is not about. Such steps
    # are what the verifier labels as exceptions.
    actions: ClassVar[tuple[Action, ...]] = ("left", "right", "grab", "release")

    def __init__(self, config: GrabberConfig | None = None, **overrides: Any) -> None:
        """Build the domain from a config, with single settings replaced by keyword."""
        # Keyword arguments win over the config; the config itself is frozen, so a copy is made.
        self.cfg = replace(config or GrabberConfig(), **overrides)
        # The executor reads the episode limit from the domain.
        self.max_steps = self.cfg.max_steps
        # Item names ``i1`` .. ``in``.
        self.items = tuple(f"i{k}" for k in range(1, self.cfg.n_items + 1))
        # The typed objects every state carries: hand, marker, positions and items.
        objects = {Obj(HAND, "hand"), Obj(MARKER, "marker")}
        objects |= {Obj(p, "pos") for p in POSITIONS}
        objects |= {Obj(i, "item") for i in self.items}
        self._objects = frozenset(objects)

    def reset(self, rng: np.random.Generator) -> State:
        """A random start: hand anywhere, items on non-bin positions, nothing held or stored."""
        # The marker always sits on the last position.
        atoms = {Atom("at", (MARKER, POSITIONS[-1]))}
        # The hand starts on any of the five positions, the bin included.
        atoms.add(Atom("at", (HAND, POSITIONS[int(rng.integers(len(POSITIONS)))])))
        # Items never lie on the bin.
        spots = POSITIONS[1:]
        if self.cfg.distinct:
            # Sample without replacement: no two items share a position.
            picks = [int(k) for k in rng.choice(len(spots), size=len(self.items), replace=False)]
        else:
            # Independent draws: several items may lie on the same position.
            picks = [int(rng.integers(len(spots))) for _ in self.items]
        # Place each item on its drawn position.
        for item, k in zip(self.items, picks, strict=True):
            atoms.add(Atom("at", (item, spots[k])))
        return State(frozenset(atoms), self._objects)

    def step(self, state: State, action: Action, rng: np.random.Generator) -> Transition:
        """Apply ``action``; deterministic, ``rng`` is unused."""
        # Reject action names the domain does not have.
        self.validate_action(action)
        # Where the hand is; every action depends on it.
        here = hand_position(state)
        # Every step costs ``step_reward``; bonuses and penalties are added below. By default
        # the state does not change.
        reward = self.cfg.step_reward
        next_state = state
        if action in ("left", "right"):
            # Index of the neighbouring position in the direction of the move.
            k = POSITIONS.index(here) + (-1 if action == "left" else 1)
            # Move the hand if that position exists; at either end of the line nothing happens.
            if 0 <= k < len(POSITIONS):
                next_state = state.with_atoms(
                    add=[Atom("at", (HAND, POSITIONS[k]))], remove=[Atom("at", (HAND, here))]
                )
        elif action == "grab":
            # The items lying under the hand, lowest index first. The marker can share the
            # position but is not an item, so it is filtered out.
            under = sorted(
                (a.args[0] for a in state.atoms_with("at") if a.args[1] == here
                 and a.args[0] in self.items),
                key=index_of,
            )
            if state.atoms_with("held") or not under:
                # Grabbing with a full hand or with no item in reach is penalised.
                reward += self.cfg.illegal_reward
            else:
                # Take the lowest-numbered item: it stops being ``at`` a position and
                # becomes ``held``. This is the planted rule that makes the result of
                # ``grab`` depend on items the subtask does not mention.
                next_state = state.with_atoms(
                    add=[Atom("held", (under[0],))], remove=[Atom("at", (under[0], here))]
                )
                reward += self.cfg.grab_reward
        else:
            # The only remaining action is ``release``. At most one item is held; sorting
            # just makes the choice well defined.
            held = sorted(a.args[0] for a in state.atoms_with("held"))
            if held and here == BIN:
                # Releasing at the bin stores the held item.
                next_state = state.with_atoms(
                    add=[Atom("stored", (held[0],))], remove=[Atom("held", (held[0],))]
                )
                reward += self.cfg.store_reward
            else:
                # Releasing with an empty hand or away from the bin is penalised.
                reward += self.cfg.illegal_reward
        # The episode ends when every item is stored.
        done = self.is_success(next_state)
        return Transition(next_state, reward, done, {"success": done})

    def goal(self, state: State) -> Goal:
        """The task goal handed to the planner: every item stored."""
        return frozenset(Literal(Atom("stored", (i,))) for i in self.items)

    def is_success(self, state: State) -> bool:
        """True if every item is stored."""
        return all(state.holds(Atom("stored", (i,))) for i in self.items)


def hand_position(state: State) -> str:
    """The position the hand is at in ``state``."""
    # ``at`` atoms exist for the hand, the marker and lying items; pick the hand's.
    for atom in state.atoms_with("at"):
        if atom.args[0] == HAND:
            return atom.args[1]
    # A state without a hand position is not a Grabber state.
    raise ValueError("state has no hand position")


# Operator ``get(X)``: make item X held. It applies while X lies on some position P and no
# item is held (``Y`` is a free variable: there must be no held item at all). The planner's
# model says the hand ends on P holding X. Complete when ``held(X)``.
GET = OperatorSpec(
    name="get",
    params=(("X", "item"),),
    preconditions=_lits(f"at({HAND},P0)", "at(X,P)", "not held(Y)"),
    add=_atoms("held(X)", f"at({HAND},P)"),
    delete=_atoms("at(X,P)", f"at({HAND},P0)"),
    termination=_lits("held(X)"),
    terminal_reward=10.0,
)

# Operator ``put(X)``: store the held item X. It applies while X is held; the planner's model
# says the hand ends at the bin with X stored. Complete when ``stored(X)``.
PUT = OperatorSpec(
    name="put",
    params=(("X", "item"),),
    preconditions=_lits(f"at({HAND},P0)", "held(X)"),
    add=_atoms("stored(X)", f"at({HAND},{BIN})"),
    delete=_atoms("held(X)", f"at({HAND},P0)"),
    termination=_lits("stored(X)"),
    terminal_reward=10.0,
)


class GrabberPlanner(Planner):
    """Store whatever is held, then fetch and store the remaining items in index order."""

    def __init__(self, terminal_reward: float = 10.0) -> None:
        """Copy ``GET`` and ``PUT`` with the requested terminal reward."""
        # The specs are frozen, so the reward is set on copies.
        self.get = replace(GET, terminal_reward=terminal_reward)
        self.put = replace(PUT, terminal_reward=terminal_reward)
        # The attribute every planner exposes: the operators it can put in a plan.
        self.operator_specs = (self.get, self.put)

    def plan(self, state: State, goal: Goal) -> list[OperatorInstance]:
        """``put`` for a held item, then ``get`` and ``put`` for each item not yet stored."""
        plan: list[OperatorInstance] = []
        # An item that is already in the hand only needs to be stored. This case arises when
        # the plan is made in the middle of an episode.
        held = sorted(a.args[0] for a in state.atoms_with("held"))
        for item in held:
            plan.append(self.put.instantiate((item,)))
        # The items the goal wants stored that are neither stored nor held, by index.
        pending = sorted(
            (lit.atom.args[0] for lit in goal
             if not state.holds(lit.atom) and lit.atom.args[0] not in held),
            key=index_of,
        )
        # Each of them is fetched and then stored before the next one is fetched.
        for item in pending:
            plan += [self.get.instantiate((item,)), self.put.instantiate((item,))]
        return plan


# A correct hand-written DBN for turn_on(S) in Switches: Next node -> Now parents.
# ``S`` is the operator's own switch and ``Q`` stands for any other switch. Only ``on(S)``,
# ``locked(S)`` and the action reach ``reward`` and ``terminated``, so the kept set derived
# from this DBN is {on(S), locked(S)}, the planted answer.
SWITCHES_DBN: dict[str, list[str]] = {
    "on(S)": ["on(S)", "locked(S)", "action"],
    "locked(S)": ["locked(S)"],
    "dusty(S)": ["dusty(S)", "action"],
    "on(Q)": ["on(Q)", "locked(Q)", "action"],
    "locked(Q)": ["locked(Q)"],
    "dusty(Q)": ["dusty(Q)", "action"],
    "reward": ["on(S)", "locked(S)", "action"],
    "terminated": ["on(S)", "locked(S)", "action"],
}


# ---------------------------------------------------------------------------- adapters
# These imports are placed here, after the domains, to keep each part of the file together
# with what it needs; the ``noqa`` markers silence the "import not at top" warning.
from collections.abc import Iterator, Sequence  # noqa: E402
from itertools import product  # noqa: E402

from reprel.verification.adapter import register_adapter  # noqa: E402


class SwitchesAdapter:
    """Every combination of the boolean predicates is legal, except a broken mirror."""

    def __init__(self, domain: Switches) -> None:
        """Remember the domain; it supplies the switches, the predicates and ``close``."""
        self.domain = domain

    def is_valid(self, state: State) -> bool:
        """True if ``state`` uses only this variant's predicates and satisfies its invariant."""
        # A predicate of another variant (``jammed`` in plain Switches, say) makes it illegal.
        if any(a.pred not in self.domain.predicates for a in state.atoms):
            return False
        # A state is consistent exactly when ``close`` has nothing to repair. This is what
        # rejects ``sealed`` differing from ``locked`` in the mirror variant.
        return self.domain.close(state) == state

    def argument_values(self, state: State, atom: Atom, index: int) -> Sequence[str]:
        """The values an argument can take: every predicate has one slot, any switch fits."""
        return self.domain.switches

    def describe(self, state: State) -> str:
        """The state as its sorted atoms on one line."""
        return " ".join(state.to_strings())

    def enumerate_states(self) -> Iterator[State]:
        """Every legal state once: all on/off combinations of the free atoms."""
        # ``sealed`` is not free, because ``close`` derives it from ``locked``.
        free = [p for p in self.domain.predicates if p != "sealed"]
        # One boolean per (free predicate, switch).
        bits = [Atom(p, (s,)) for p in free for s in self.domain.switches]
        # The object set is the same in every state; take it from any reset state.
        objects = self.domain.reset(np.random.default_rng(0)).objects
        # Go through all 2^len(bits) truth assignments and keep the atoms set to True.
        for mask in product((False, True), repeat=len(bits)):
            atoms = frozenset(b for b, on in zip(bits, mask, strict=True) if on)
            # ``close`` adds the derived atoms, so each yielded state is legal.
            yield self.domain.close(State(atoms, objects))


class GrabberAdapter:
    """Legal: the hand on one position, the marker on the last one, every item exactly one of
    lying on a position other than the bin, held, or stored, and at most one item held."""

    def __init__(self, domain: Grabber) -> None:
        """Remember the domain; it supplies the items and the ``distinct`` setting."""
        self.domain = domain

    def is_valid(self, state: State) -> bool:
        """True if ``state`` satisfies every rule in the class description."""
        # Object name -> the positions it is ``at`` (a legal state has at most one each).
        where: dict[str, list[str]] = {}
        for a in state.atoms_with("at"):
            where.setdefault(a.args[0], []).append(a.args[1])
        # The marker must be on the last position only, and the hand on exactly one position.
        if where.get(MARKER) != [POSITIONS[-1]] or len(where.get(HAND, [])) != 1:
            return False
        # The items that are held and those that are stored.
        held = {a.args[0] for a in state.atoms_with("held")}
        stored = {a.args[0] for a in state.atoms_with("stored")}
        # The hand holds at most one item.
        if len(held) > 1:
            return False
        for item in self.domain.items:
            spots = where.get(item, [])
            # Each item is in exactly one of three conditions (lying, held, stored), and a
            # lying item is never on the bin. Booleans count as 0 or 1 in the sum.
            if len(spots) + (item in held) + (item in stored) != 1 or BIN in spots:
                return False
        # With ``distinct``, no two lying items may share a position.
        lying = [s for item in self.domain.items for s in where.get(item, [])]
        return not self.domain.cfg.distinct or len(set(lying)) == len(lying)

    def argument_values(self, state: State, atom: Atom, index: int) -> Sequence[str]:
        """The values an argument can take; only the position of an ``at`` atom can vary."""
        # Every other argument (an object name, or the item of ``held``/``stored``) is fixed:
        # returning the single current value tells the verifier not to vary it.
        if atom.pred != "at" or index != 1:
            return (atom.args[index],)
        # The hand can be on any position.
        if atom.args[0] == HAND:
            return POSITIONS
        # The marker has one position; an item can lie anywhere except on the bin.
        return (POSITIONS[-1],) if atom.args[0] == MARKER else POSITIONS[1:]

    def describe(self, state: State) -> str:
        """The state as its sorted atoms on one line, without the marker (it never changes)."""
        return " ".join(a for a in state.to_strings() if not a.startswith(f"at({MARKER}"))

    def enumerate_states(self) -> Iterator[State]:
        """Every legal state once: each hand position with each condition of each item."""
        # The object set is the same in every state; take it from any reset state.
        objects = self.domain.reset(np.random.default_rng(0)).objects
        # What an item can be: lying on one of the four non-bin positions, held, or stored.
        # The second element is the position, or empty for held and stored.
        options = [*(("at", p) for p in POSITIONS[1:]), ("held", ""), ("stored", "")]
        for hand in POSITIONS:
            # One option per item, in every combination.
            for combo in product(options, repeat=len(self.domain.items)):
                # The marker and the hand first, then one atom per item.
                atoms = {Atom("at", (MARKER, POSITIONS[-1])), Atom("at", (HAND, hand))}
                for item, (kind, pos) in zip(self.domain.items, combo, strict=True):
                    atoms.add(Atom("at", (item, pos)) if kind == "at" else Atom(kind, (item,)))
                state = State(frozenset(atoms), objects)
                # The combinations include illegal states (two items held, or items sharing
                # a position under ``distinct``); ``is_valid`` filters them out.
                if self.is_valid(state):
                    yield state


# Register the adapters under the domains' registry names, so that ``make_adapter(domain)``
# finds them. The four Switches variants share one adapter class.
for _name in ("switches", "switches_joint", "switches_mirror", "noisy"):
    register_adapter(_name)(SwitchesAdapter)
register_adapter("grabber")(GrabberAdapter)


# ---------------------------------------------------------------------- counting wrappers
class CountingSwitches(Switches):
    """Counts calls to ``step`` so tests can check the verifier's own step counters."""

    # Number of ``step`` calls so far. The first ``+=`` creates a per-instance counter.
    calls = 0

    def step(self, state: State, action: Action, rng: np.random.Generator) -> Transition:
        """Count the call, then step as ``Switches`` does."""
        self.calls += 1
        return super().step(state, action, rng)


class CountingGrabber(Grabber):
    """Counts calls to ``step``, like ``CountingSwitches`` but for ``Grabber``."""

    # Number of ``step`` calls so far. The first ``+=`` creates a per-instance counter.
    calls = 0

    def step(self, state: State, action: Action, rng: np.random.Generator) -> Transition:
        """Count the call, then step as ``Grabber`` does."""
        self.calls += 1
        return super().step(state, action, rng)


# ------------------------------------------------------------------- registry entries
from reprel.core.domain import register_domain  # noqa: E402
from reprel.planning.registry import register_planner  # noqa: E402

# Register the domains and their planners by name, so that the scripts can build them from a
# config (``domain: {name: switches}``) exactly as they build a real domain. The counting
# wrappers are not registered; tests construct them directly.
for _cls in (Switches, SwitchesJoint, SwitchesMirror, Noisy, Grabber):
    register_domain(_cls.name)(_cls)
# All Switches variants have the same operator and therefore the same planner.
for _name in ("switches", "switches_joint", "switches_mirror", "noisy"):
    register_planner(_name)(SwitchesPlanner)
register_planner("grabber")(GrabberPlanner)


# Hand-written DBNs for Grabber, role facts only: Next node -> Now parents, per operator.
# "Role facts only" means the DBNs mention the hand and the operator's own item X, and no
# other item. They are what a careful person would write, and they are knowingly incomplete:
# because ``grab`` takes the lowest-numbered item under the hand, facts about other items
# also matter, and the verifier is expected to find those cases as exceptions.
GRABBER_DBN: dict[str, dict[str, list[str]]] = {
    "get": {
        "reward": ["at(hand,Pos)", "at(X,Pos)", "action"],
        "terminated": ["at(hand,Pos)", "at(X,Pos)", "action"],
        "at(hand,Pos)": ["at(hand,Pos)", "action"],
        "at(X,Pos)": ["at(X,Pos)", "at(hand,Pos)", "action"],
    },
    "put": {
        "reward": ["at(hand,Pos)", "held(X)", "action"],
        "terminated": ["at(hand,Pos)", "held(X)", "action"],
        "at(hand,Pos)": ["at(hand,Pos)", "action"],
    },
}
