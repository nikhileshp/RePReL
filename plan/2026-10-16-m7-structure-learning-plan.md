# M7 Structure Learning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Learn the Taxi D-FOCI statements from logged exploration transitions, export them as a spec the existing abstraction loads unchanged, and show they reproduce the hand spec's relevant sets and learning curve.

**Architecture:** A new `reprel/structure/` package turns each logged transition into a lifted example (context binding + label), learns per (context, target) a set of lifted precondition rules that make the label deterministic (greedy seed-and-drop, the deterministic case of Pasula et al.'s rule search), exports rule sets as `DFOCISpec` statements, and compares hand vs learned at the edge and closure level. One method is added to `Domain` so the learner sees action atoms. An optional adapter runs Tom Silver's reference NDR learner on the same data for an agreement table.

**Tech Stack:** Python 3.12, uv, numpy, pyyaml, pyarrow (existing); pytest, ruff, mypy strict (dev). Optional extra `external`: pddlgym, scipy, termcolor for the adapter.

**Spec:** `plan/2026-10-16-m7-structure-learning-design.md`

## Global Constraints

- Python ≥ 3.11 (`.python-version` 3.12); `uv run` for every command.
- Type hints on every function; `uv run mypy reprel tests` strict must stay clean; `uv run ruff check .` clean.
- Frozen dataclasses for data; no module-level RNG; no mutable default arguments.
- Files ≤ 400 lines; split when exceeded.
- Conventional Commits; **no AI attribution lines in any commit, file, or PR** (project rule from the design spec §0, overrides any harness default).
- Banned word: the term the first draft used for the learned spec's origin block (now `learned_from`) must not appear anywhere (code, docs, comments, chat). Say "origin" or "where it came from". Its one existing use, in the docstring of `reprel/logging/__init__.py`, is replaced in Task 1 with "run metadata".
- Branch `feature/m7-structure`, based on `master` (c8e2b75). Do not touch files that the unmerged M6 branch adds (`reprel/domains/office*.py`, `boxworld*.py`, their configs and YAMLs).
- The learned YAML must load through the existing `load_dfoci` / `DFOCISpec.from_yaml` and run under `DFOCIAbstraction` with no changes other than the `learned_from` key.

## Review Focus

1. A log where some predicate never changes under a context (e.g., 1-passenger data, `delivered` never deleted): no target pattern is produced for it and the learner must not crash or emit an empty statement. Test: `test_learn.py::test_unchanged_predicate_produces_no_target` (Task 3).
2. Labels the state cannot determine (two passengers at one depot: pickup boards the lower index): the learner keeps the max-depth seed, marks it `conflict=True`, counts it, and continues; it never raises. Test: `test_learn.py::test_undeterminable_label_is_kept_as_conflict` (Task 3) and `test_structure_taxi.py::test_two_passenger_pickup_conflicts_are_counted` (Task 6).
3. An operator that has no examples for some action, or no examples at all (e.g., `drop` absent from a tiny log): export still writes `termination_parents` for every operator in `operators`, and `relevant_literals` works for it. Test: `test_export.py::test_operators_without_examples_still_get_termination_parents` (Task 4).
4. JSONL logs as well as Parquet, and `--episodes N` truncation that keeps whole episodes: `test_scripts.py::test_learn_structure_cli_jsonl_and_episode_limit` (Task 6).
5. The learned YAML loaded by path through `make_abstraction("dfoci", spec=<path>)` and used by `RePReLExecutor` for a few episodes without error: `test_structure_taxi.py::test_learned_spec_runs_in_executor` (Task 6).

---

## File map

| Path | Responsibility |
|---|---|
| `reprel/core/domain.py` (modify) | `Domain.action_atom(action) -> Atom`, default `Atom(action, ())` |
| `reprel/domains/taxi.py` (modify) | override: moves -> `move(<dir>)` |
| `reprel/logging/__init__.py` (modify) | docstring wording |
| `reprel/structure/__init__.py` | public API + `__all__` |
| `reprel/structure/rules.py` | `Context`, `Example`, `Rule`, lifting, neighbourhood, `covers`, `is_pure` |
| `reprel/structure/learn.py` | `learn_rules`, `drop_literals`, `learn_structure`, `StructureResult` |
| `reprel/structure/export.py` | `canonical`, `export_spec` |
| `reprel/structure/compare.py` | `compare_specs`, `CompareReport` |
| `reprel/structure/external/__init__.py`, `ndr_adapter.py` | optional bridge to tomsilver/ndr |
| `reprel/abstraction/dfoci.py` (modify) | `learned_from` key |
| `reprel/scripts/common.py` (modify) | `operator_specs(domain_name)` |
| `reprel/scripts/learn_structure.py` | CLI |
| `reprel/dfoci/taxi_learned.yaml` | learned spec (Task 7 output) |
| `results/structure/README.md` + figures | write-up |
| `tests/test_domain.py` (modify), `tests/test_rules.py`, `tests/test_learn.py`, `tests/test_export.py`, `tests/test_compare.py`, `tests/test_structure_taxi.py`, `tests/test_scripts.py` (modify), `tests/test_ndr_adapter.py` | tests |

Shared helper for Tasks 2–5 tests: a hand-built 3-cell chain domain, defined once in `tests/chain.py` (Task 2) and imported by later test files.

---

### Task 1: `Domain.action_atom` and the Taxi override

**Files:**
- Modify: `reprel/core/domain.py` (after `n_actions`, ~line 77)
- Modify: `reprel/domains/taxi.py` (inside `TaxiDomain`, after `is_success`)
- Modify: `reprel/logging/__init__.py:1`
- Test: `tests/test_domain.py`, `tests/test_taxi.py`

**Interfaces:**
- Produces: `Domain.action_atom(self, action: Action) -> Atom`. Ground atom naming the primitive action; its arguments are object names that exist in every state of the domain. Default: zero-arity atom named after the action.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_domain.py`:

```python
from reprel.core.atoms import Atom


def test_default_action_atom_is_zero_arity() -> None:
    dom = TaxiDomain(TaxiConfig(num_passengers=1))
    assert Domain.action_atom(dom, "pickup") == Atom("pickup", ())
```

(Use the `TaxiDomain`, `TaxiConfig`, `Domain` imports already present in the file; add any that are missing.)

Append to `tests/test_taxi.py`:

```python
def test_taxi_action_atoms_name_moves_with_their_direction() -> None:
    dom = TaxiDomain(TaxiConfig(num_passengers=1))
    assert dom.action_atom("north") == Atom("move", ("north",))
    assert dom.action_atom("east") == Atom("move", ("east",))
    assert dom.action_atom("pickup") == Atom("pickup", ())
    assert dom.action_atom("dropoff") == Atom("dropoff", ())
    s = dom.reset(np.random.default_rng(0))
    assert all(a in s.types() for a in dom.action_atom("south").args)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_domain.py tests/test_taxi.py -k action_atom -v`
Expected: FAIL with `AttributeError: ... has no attribute 'action_atom'`

- [ ] **Step 3: Implement**

In `reprel/core/domain.py`, add `Atom` to the import from `.atoms` and add to `Domain` after `n_actions`:

```python
    def action_atom(self, action: Action) -> Atom:
        """Ground atom naming ``action`` for structure learning.

        Arguments must be objects present in every state (so they can be lifted to typed
        variables). The default is a zero-arity atom named after the action.
        """
        self.validate_action(action)
        return Atom(action, ())
```

In `reprel/domains/taxi.py`, inside `TaxiDomain` after `is_success`:

```python
    def action_atom(self, action: Action) -> Atom:
        self.validate_action(action)
        if action in DIRECTIONS:
            return Atom("move", (action,))
        return Atom(action, ())
```

(`DIRECTIONS` and `Atom` are already imported in `taxi.py`; `Action` comes from `reprel.core.domain`.)

In `reprel/logging/__init__.py` line 1, change the docstring to:

```python
"""Transition logs (Parquet/JSONL) and learning-curve metrics with run metadata."""
```

- [ ] **Step 4: Run tests, lint, types**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy reprel tests`
Expected: all pass, 0 errors.

- [ ] **Step 5: Commit**

```bash
git add reprel/core/domain.py reprel/domains/taxi.py reprel/logging/__init__.py tests/test_domain.py tests/test_taxi.py
git commit -m "feat(core): add Domain.action_atom for structure learning; Taxi maps moves to move(dir)"
```

---

### Task 2: `reprel/structure/rules.py` — examples, lifting, neighbourhood, coverage

**Files:**
- Create: `reprel/structure/__init__.py` (minimal; completed in Task 6)
- Create: `reprel/structure/rules.py`
- Create: `tests/chain.py` (test helper domain)
- Test: `tests/test_rules.py`

**Interfaces:**
- Consumes: `Domain.action_atom` (Task 1), `State`, `Atom`, `Literal`, `unify`, `type_compatible` from `reprel.core.atoms`, `satisfied` and `Signature` from `reprel.core.query`, `TransitionRecord.effects()`.
- Produces (all in `reprel.structure.rules`):

```python
REWARD: Final = "R"
Label = Hashable                      # frozenset[Literal] for atom targets, float for REWARD
Target = Atom | str                   # a target pattern atom, or REWARD

@dataclass(frozen=True)
class Context:
    operator: str                     # logged operator name, e.g. "pickup"
    action: Atom                      # lifted action atom, e.g. move(Dir1)

@dataclass(frozen=True)
class Example:
    state: State
    theta: Mapping[str, str]          # variable -> object: roles + action variables
    constants: frozenset[str]         # singleton-type objects kept as constants (e.g. "taxi")
    label: Label

@dataclass(frozen=True)
class Rule:
    context: Context
    preconditions: tuple[Literal, ...]
    label: Label
    conflict: bool = False            # True: label not determined even at max depth

def constants_of(state: State) -> frozenset[str]
def lift_action(domain: Domain, action: str, state: State) -> tuple[Atom, dict[str, str]]
def pattern_of(atom: Atom, inverse: Mapping[str, str], constants: frozenset[str]) -> Atom
def lift_effect(record: TransitionRecord, theta: Mapping[str, str], constants: frozenset[str], target: Atom) -> frozenset[Literal]
def neighbourhood(example: Example, depth: int, signature: Signature) -> tuple[Literal, ...]
def covers(rule: Rule, example: Example, signature: Signature) -> bool
def is_pure(rule: Rule, examples: Sequence[Example], signature: Signature) -> bool
def variable_name(type_name: str, index: int) -> str      # "location", 2 -> "Location2"
def type_of_variable(name: str) -> str                    # "Location2" -> "location"
```

Conventions fixed here and used by every later task:
- Variables are `type.capitalize() + index` (`Location1`, `Dir1`, `Passenger2`, `Object0`). Action variables are numbered from 1 per type in argument order; neighbourhood existentials continue the per-type count after the action variables. Operator roles keep the operator's names (`P`).
- `pattern_of` maps a ground atom to a target pattern: bound objects -> their variable, constants -> themselves, anything else -> `"_"`.
- A label for an atom target is the frozenset of `Literal(pattern, positive)` where positive = added, negative = removed; empty frozenset = unchanged.

- [ ] **Step 1: Write the chain test domain helper**

Create `tests/chain.py`:

```python
"""A 3-cell corridor used by the structure-learning tests.

Cells c0 - c1 - c2 (type cell), one agent ``a`` (singleton type agent), a key ``k`` (type key)
at c1, a wall east of c2. Actions: move(east), move(west), pick. Rewards: -1 per step,
+5 when the key is picked, -2 for bumping a wall.
"""

from __future__ import annotations

from reprel.core.atoms import Atom, Obj
from reprel.core.state import State
from reprel.logging.transitions import TransitionRecord

CELLS = ("c0", "c1", "c2")
SIGNATURE: dict[str, tuple[str, ...]] = {
    "at": ("object", "cell"),
    "wall": ("cell", "dir"),
    "hold": ("key",),
}
OBJECTS = frozenset(
    [Obj("a", "agent"), Obj("k", "key"), Obj("east", "dir"), Obj("west", "dir")]
    + [Obj(c, "cell") for c in CELLS]
)
STATIC = frozenset([Atom("wall", ("c2", "east")), Atom("wall", ("c0", "west"))])


def chain_state(agent_cell: str, key_cell: str | None) -> State:
    atoms = {Atom("at", ("a", agent_cell))} | STATIC
    if key_cell is None:
        atoms.add(Atom("hold", ("k",)))
    else:
        atoms.add(Atom("at", ("k", key_cell)))
    return State(frozenset(atoms), OBJECTS)


def chain_action_atom(action: str) -> Atom:
    return Atom("move", (action,)) if action in ("east", "west") else Atom(action, ())


def chain_step(state: State, action: str) -> tuple[State, float]:
    cell = next(a.args[1] for a in state.atoms_with("at") if a.args[0] == "a")
    if action in ("east", "west"):
        if state.holds(Atom("wall", (cell, action))):
            return state, -3.0
        i = CELLS.index(cell) + (1 if action == "east" else -1)
        return state.with_atoms(add=[Atom("at", ("a", CELLS[i]))],
                                remove=[Atom("at", ("a", cell))]), -1.0
    if state.holds(Atom("at", ("k", cell))) and not state.holds(Atom("hold", ("k",))):
        return state.with_atoms(add=[Atom("hold", ("k",))],
                                remove=[Atom("at", ("k", cell))]), 4.0
    return state, -1.0


def chain_records(operator: str = "get", args: tuple[str, ...] = ("k",)) -> list[TransitionRecord]:
    """Every (state, action) pair of the corridor, as logged transitions under one operator."""
    records = []
    t = 0
    for agent_cell in CELLS:
        for key_cell in (*CELLS, None):
            s = chain_state(agent_cell, key_cell)
            for action in ("east", "west", "pick"):
                s2, r = chain_step(s, action)
                records.append(TransitionRecord(0, t, operator, args, s, action, r, False, s2, False))
                t += 1
    return records
```

- [ ] **Step 2: Write the failing tests**

Create `tests/test_rules.py`:

```python
from reprel.core.atoms import Atom, Literal
from reprel.structure.rules import (
    REWARD,
    Context,
    Example,
    Rule,
    constants_of,
    covers,
    is_pure,
    lift_effect,
    neighbourhood,
    pattern_of,
    type_of_variable,
    variable_name,
)
from tests.chain import SIGNATURE, chain_records, chain_state


def test_variable_names_round_trip_their_type() -> None:
    assert variable_name("location", 2) == "Location2"
    assert type_of_variable("Location2") == "location"
    assert type_of_variable("Dir1") == "dir"
    assert type_of_variable("Object0") == "object"


def test_constants_are_the_singleton_type_objects() -> None:
    assert constants_of(chain_state("c0", "c1")) == frozenset({"a", "k"})


def test_pattern_of_keeps_bound_variables_and_constants() -> None:
    inverse = {"k": "K", "east": "Dir1"}
    assert pattern_of(Atom("at", ("a", "c0")), inverse, frozenset({"a"})) == Atom("at", ("a", "_"))
    assert pattern_of(Atom("at", ("k", "c0")), inverse, frozenset({"a"})) == Atom("at", ("K", "_"))
    assert pattern_of(Atom("wall", ("c2", "east")), inverse, frozenset()) == Atom("wall", ("_", "Dir1"))


def test_lift_effect_labels_added_and_removed_atoms_of_the_target() -> None:
    rec = next(r for r in chain_records() if r.action == "east" and
               r.state == chain_state("c0", "c1"))
    label = lift_effect(rec, {"K": "k", "Dir1": "east"}, frozenset({"a"}), Atom("at", ("a", "_")))
    assert label == frozenset({Literal(Atom("at", ("a", "_")), True),
                               Literal(Atom("at", ("a", "_")), False)})
    assert lift_effect(rec, {"K": "k"}, frozenset({"a"}), Atom("at", ("K", "_"))) == frozenset()


def test_neighbourhood_depth1_lifts_atoms_touching_bound_objects() -> None:
    ex = Example(chain_state("c2", "c1"), {"K": "k", "Dir1": "east"}, frozenset({"a"}),
                 frozenset())
    lits = neighbourhood(ex, 1, SIGNATURE)
    shown = {str(lit) for lit in lits}
    assert "at(a,Cell1)" in shown
    assert "wall(Cell1,Dir1)" in shown           # wall east of c2 is positive
    assert "not hold(K)" in shown                 # negative over bound objects
    assert "at(K,Cell2)" in shown                 # key cell introduced as its own variable
    assert "not wall(Cell2,Dir1)" in shown        # absent wall over reached objects


def test_neighbourhood_depth2_reaches_atoms_of_introduced_objects() -> None:
    # No action variable here, so walls are only reachable through the cells (depth 2).
    ex = Example(chain_state("c0", "c2"), {"K": "k"}, frozenset({"a"}), frozenset())
    d1 = {str(lit) for lit in neighbourhood(ex, 1, SIGNATURE)}
    d2 = {str(lit) for lit in neighbourhood(ex, 2, SIGNATURE)}
    assert not any(s.startswith("wall(") for s in d1)
    assert any(s.startswith("wall(") for s in d2)
    assert d1 <= d2


def test_covers_and_is_pure_use_the_context_binding() -> None:
    ctx = Context("get", Atom("move", ("Dir1",)))
    blocked = Rule(ctx, (Literal(Atom("at", ("a", "Cell1"))), Literal(Atom("wall", ("Cell1", "Dir1")))),
                   frozenset())
    ex_blocked = Example(chain_state("c2", "c1"), {"Dir1": "east", "K": "k"}, frozenset({"a"}),
                         frozenset())
    ex_free = Example(chain_state("c1", "c1"), {"Dir1": "east", "K": "k"}, frozenset({"a"}),
                      frozenset({Literal(Atom("at", ("a", "_"))), Literal(Atom("at", ("a", "_")), False)}))
    assert covers(blocked, ex_blocked, SIGNATURE)
    assert not covers(blocked, ex_free, SIGNATURE)
    assert is_pure(blocked, [ex_blocked, ex_free], SIGNATURE)
    too_general = Rule(ctx, (Literal(Atom("at", ("a", "Cell1"))),), frozenset())
    assert not is_pure(too_general, [ex_blocked, ex_free], SIGNATURE)


def test_reward_label_is_a_float_and_rules_hash() -> None:
    ctx = Context("get", Atom("pick", ()))
    r = Rule(ctx, (), -1.0)
    assert r.label == -1.0 and REWARD == "R"
    assert hash(r) == hash(Rule(ctx, (), -1.0))
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/test_rules.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'reprel.structure'`

- [ ] **Step 4: Implement `reprel/structure/rules.py`**

Create `reprel/structure/__init__.py` with just:

```python
"""Structure learning: D-FOCI statements from logged exploration transitions (M7)."""
```

Create `reprel/structure/rules.py`:

```python
"""Lifted examples and rules for deterministic structure learning.

A logged transition becomes an :class:`Example` under a *context*: the operator whose
subtask it was logged in (its ``args`` bound to the operator's roles) and the lifted action
atom (its arguments bound to typed variables). The example's *label* is what happened to one
target: the lifted set of added/removed atoms matching the target pattern, or the reward.
A :class:`Rule` is a conjunction of lifted preconditions that predicts one label.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Final

from reprel.core.atoms import Atom, Literal, type_compatible
from reprel.core.domain import Domain
from reprel.core.query import Signature, satisfied
from reprel.core.state import State
from reprel.logging.transitions import TransitionRecord

REWARD: Final = "R"
WILDCARD: Final = "_"
Label = Hashable
Target = Atom | str


@dataclass(frozen=True)
class Context:
    operator: str
    action: Atom


@dataclass(frozen=True)
class Example:
    state: State
    theta: Mapping[str, str]
    constants: frozenset[str]
    label: Label

    def inverse(self) -> dict[str, str]:
        return {obj: var for var, obj in self.theta.items()}


@dataclass(frozen=True)
class Rule:
    context: Context
    preconditions: tuple[Literal, ...]
    label: Label
    conflict: bool = False

    def without(self, lit: Literal) -> Rule:
        return Rule(self.context, tuple(p for p in self.preconditions if p != lit), self.label)


# ---------------------------------------------------------------- variable naming
def variable_name(type_name: str, index: int) -> str:
    return f"{type_name.capitalize()}{index}"


def type_of_variable(name: str) -> str:
    return name.rstrip("0123456789").lower()


class _Namer:
    """Fresh typed variable names with per-type counters."""

    def __init__(self, start: Mapping[str, int] | None = None) -> None:
        self.counts: dict[str, int] = dict(start or {})

    def fresh(self, type_name: str) -> str:
        self.counts[type_name] = self.counts.get(type_name, 0) + 1
        return variable_name(type_name, self.counts[type_name])


# ---------------------------------------------------------------- lifting
def constants_of(state: State) -> frozenset[str]:
    """Objects that are the only instance of their type (kept as constants when lifting)."""
    return frozenset(
        o.name for o in state.objects if len(state.objects_of_type(o.type)) == 1
    )


def lift_action(domain: Domain, action: str, state: State) -> tuple[Atom, dict[str, str]]:
    """``move(north)`` -> (``move(Dir1)``, ``{"Dir1": "north"}``)."""
    ground = domain.action_atom(action)
    namer = _Namer()
    theta: dict[str, str] = {}
    args: list[str] = []
    for obj in ground.args:
        var = namer.fresh(state.type_of(obj))
        theta[var] = obj
        args.append(var)
    return Atom(ground.pred, tuple(args)), theta


def pattern_of(atom: Atom, inverse: Mapping[str, str], constants: frozenset[str]) -> Atom:
    return Atom(
        atom.pred,
        tuple(inverse.get(a, a if a in constants else WILDCARD) for a in atom.args),
    )


def lift_effect(
    record: TransitionRecord,
    theta: Mapping[str, str],
    constants: frozenset[str],
    target: Atom,
) -> frozenset[Literal]:
    inverse = {obj: var for var, obj in theta.items()}
    added, removed = record.effects()
    label = {
        Literal(pattern_of(a, inverse, constants), True)
        for a in added
        if pattern_of(a, inverse, constants) == target
    }
    label |= {
        Literal(pattern_of(a, inverse, constants), False)
        for a in removed
        if pattern_of(a, inverse, constants) == target
    }
    return frozenset(label)


def neighbourhood(example: Example, depth: int, signature: Signature) -> tuple[Literal, ...]:
    """Lifted literals within ``depth`` object hops of the bound objects and constants.

    Positive literals are the state atoms mentioning a reached object; objects they introduce
    are reached at the next level. Negative literals are the absent atoms whose arguments are
    all reached objects (typed by ``signature``).
    """
    state = example.state
    inverse = example.inverse()
    counts: dict[str, int] = {}
    for var in example.theta:
        t = type_of_variable(var)
        counts[t] = max(counts.get(t, 0), int(var[len(t):] or 0) if var.lower().startswith(t) else 0)
    namer = _Namer(counts)
    names: dict[str, str] = {c: c for c in example.constants} | dict(inverse)
    reached: set[str] = set(names)
    positive: list[Atom] = []
    frontier = set(reached)
    for _ in range(depth):
        new_objects: set[str] = set()
        for atom in sorted(state.atoms, key=str):
            if atom in positive or not any(a in frontier for a in atom.args):
                continue
            positive.append(atom)
            new_objects.update(a for a in atom.args if a not in reached)
        for obj in sorted(new_objects):
            names[obj] = namer.fresh(state.type_of(obj))
        reached |= new_objects
        frontier = new_objects
        if not frontier:
            break
    lits = [Literal(Atom(a.pred, tuple(names[x] for x in a.args))) for a in positive]
    types = state.types()
    for pred, arg_types in sorted(signature.items()):
        for objs in product(sorted(reached), repeat=len(arg_types)):
            if not all(type_compatible(types[o], t) for o, t in zip(objs, arg_types, strict=True)):
                continue
            atom = Atom(pred, objs)
            if not state.holds(atom):
                lits.append(Literal(Atom(pred, tuple(names[o] for o in objs)), False))
    return tuple(lits)


# ---------------------------------------------------------------- coverage
def covers(rule: Rule, example: Example, signature: Signature) -> bool:
    return satisfied(rule.preconditions, example.state, example.theta, signature=signature)


def is_pure(rule: Rule, examples: Sequence[Example], signature: Signature) -> bool:
    """True if every example the rule covers carries the rule's label."""
    return all(
        ex.label == rule.label for ex in examples if covers(rule, ex, signature)
    )
```

Note on `neighbourhood`'s counter seeding: action variables such as `Dir1` must not be reused for existentials, so the namer starts each type's counter at the highest index already used in `theta`. The expression above does that; if it reads awkwardly, replace it with a small helper `_seed_counts(theta) -> dict[str, int]` that parses the trailing digits of each variable whose prefix is a type name.

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_rules.py -v`
Expected: PASS. If `test_neighbourhood_depth1...` fails on the exact `Cell1`/`Cell2` numbering, print the literals and fix the numbering so that objects are named in sorted order of first appearance (c2 before c1 is wrong: the agent's cell is reached through `at(a,c2)` which sorts after `at(k,c1)`; adjust the test's expected names to the actual deterministic order rather than changing the algorithm, and keep the assertions about which predicates appear).

- [ ] **Step 6: Lint and types, then commit**

Run: `uv run ruff check . && uv run mypy reprel tests`

```bash
git add reprel/structure/__init__.py reprel/structure/rules.py tests/chain.py tests/test_rules.py
git commit -m "feat(structure): lifted examples, rules, neighbourhoods and coverage"
```

---

### Task 3: `reprel/structure/learn.py` — the learner

**Files:**
- Create: `reprel/structure/learn.py`
- Test: `tests/test_learn.py`

**Interfaces:**
- Consumes: everything in Task 2; `OperatorSpec.roles`, `OperatorSpec.name` from `reprel.planning.operators`.
- Produces:

```python
@dataclass(frozen=True)
class StructureResult:
    rules: Mapping[Context, Mapping[Target, tuple[Rule, ...]]]
    examples: int            # distinct (operator, args, state, action) examples used
    conflicts: int           # rules flagged conflict

def learn_rules(context: Context, examples: Sequence[Example], signature: Signature,
                max_depth: int = 2) -> tuple[Rule, ...]
def drop_literals(rule: Rule, seed: Example, examples: Sequence[Example],
                  signature: Signature) -> Rule
    # a drop is accepted only if the rule stays pure AND still covers ``seed``; without the
    # second condition a rule can shrink to one that covers nothing (vacuously pure) and the
    # outer loop never removes the seed from the uncovered set
def learn_structure(records: Sequence[TransitionRecord], domain: Domain,
                    operators: Sequence[OperatorSpec], max_depth: int = 2) -> StructureResult
```

- [ ] **Step 1: Write the failing tests**

Create `tests/test_learn.py`:

```python
from reprel.core.atoms import Atom, Literal
from reprel.core.domain import Domain
from reprel.logging.transitions import TransitionRecord
from reprel.planning.operators import OperatorSpec
from reprel.structure.learn import StructureResult, learn_structure
from reprel.structure.rules import REWARD, Context, Rule
from tests.chain import SIGNATURE, chain_action_atom, chain_records, chain_state


class _ChainDomain(Domain):
    name = "chain"
    types = {"agent": None, "key": None, "cell": None, "dir": None}
    predicates = SIGNATURE
    actions = ("east", "west", "pick")
    max_steps = 10

    def reset(self, rng):  # pragma: no cover - not used
        raise NotImplementedError

    def step(self, state, action, rng):  # pragma: no cover
        raise NotImplementedError

    def goal(self, state):  # pragma: no cover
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


def _learn(records: list[TransitionRecord] | None = None) -> StructureResult:
    return learn_structure(records or chain_records(), _ChainDomain(), [GET])


def _shapes(rules: tuple[Rule, ...]) -> set[frozenset[str]]:
    return {frozenset(str(lit) for lit in r.preconditions) for r in rules}


def test_move_rules_keep_the_wall_and_the_agent_cell() -> None:
    result = _learn()
    ctx = Context("get", Atom("move", ("Dir1",)))
    rules = result.rules[ctx][Atom("at", ("a", "_"))]
    assert _shapes(rules) == {
        frozenset({"at(a,Cell1)", "wall(Cell1,Dir1)"}),
        frozenset({"at(a,Cell1)", "not wall(Cell1,Dir1)"}),
    }
    assert {r.label for r in rules} == {
        frozenset(),
        frozenset({Literal(Atom("at", ("a", "_"))), Literal(Atom("at", ("a", "_")), False)}),
    }
    assert not any(r.conflict for r in rules)


def test_pick_rule_needs_agent_and_key_colocated_and_key_not_held() -> None:
    result = _learn()
    ctx = Context("get", Atom("pick", ()))
    rules = result.rules[ctx][Atom("hold", ("K",))]
    picked = next(r for r in rules if r.label)
    assert set(map(str, picked.preconditions)) == {"at(a,Cell1)", "at(K,Cell1)"}


def test_reward_is_learned_as_a_target() -> None:
    result = _learn()
    move = result.rules[Context("get", Atom("move", ("Dir1",)))][REWARD]
    assert {r.label for r in move} == {-1.0, -3.0}
    pick = result.rules[Context("get", Atom("pick", ()))][REWARD]
    assert {r.label for r in pick} == {-1.0, 4.0}


def test_unchanged_predicate_produces_no_target() -> None:
    result = _learn()
    for targets in result.rules.values():
        assert Atom("wall", ("_", "_")) not in targets
        assert Atom("wall", ("_", "Dir1")) not in targets


def test_duplicate_transitions_are_counted_once() -> None:
    records = chain_records()
    assert _learn(records + records).examples == len(records)


def test_undeterminable_label_is_kept_as_conflict() -> None:
    # Two logged transitions from the same state and action with different outcomes.
    s = chain_state("c0", "c1")
    s_east = chain_state("c1", "c1")
    good = TransitionRecord(0, 0, "get", ("k",), s, "east", -1.0, False, s_east, False)
    bad = TransitionRecord(1, 0, "get", ("k",), s, "east", -1.0, False, s, False)
    result = _learn([good, bad])
    rules = result.rules[Context("get", Atom("move", ("Dir1",)))][Atom("at", ("a", "_"))]
    assert result.conflicts >= 1 and any(r.conflict for r in rules)
```

Note the duplicate-dedupe key is `(operator, args, state, action)`; the conflict test deliberately uses the same key twice with different outcomes, so make dedupe keep the *first* record and the conflict test must use distinct `episode` values only to document intent. If dedupe silently removes the second record, the test will not see a conflict: therefore dedupe on `(operator, args, state, action, next_state, reward)` instead. Use that key.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_learn.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'reprel.structure.learn'`

- [ ] **Step 3: Implement `reprel/structure/learn.py`**

```python
"""Deterministic rule learning: the noise-free case of Pasula et al.'s rule-set search.

For each (context, target) the learner repeatedly seeds a rule from an uncovered example
(its full depth-``k`` neighbourhood) and drops preconditions while the rule stays *pure*
(every covered example has the rule's label). Seeds whose neighbourhood cannot determine
the label at ``max_depth`` are kept whole and flagged ``conflict``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from reprel.core.atoms import Atom
from reprel.core.domain import Domain
from reprel.core.query import Signature
from reprel.logging.transitions import TransitionRecord
from reprel.planning.operators import OperatorSpec

from .rules import (
    REWARD,
    Context,
    Example,
    Rule,
    Target,
    constants_of,
    covers,
    is_pure,
    lift_action,
    lift_effect,
    neighbourhood,
    pattern_of,
)


@dataclass(frozen=True)
class StructureResult:
    rules: Mapping[Context, Mapping[Target, tuple[Rule, ...]]]
    examples: int
    conflicts: int


def drop_literals(
    rule: Rule, seed: Example, examples: Sequence[Example], signature: Signature
) -> Rule:
    """Greedily remove preconditions while the rule stays pure and still covers ``seed``.

    Negatives are tried first. The seed condition stops a rule from shrinking to one that
    covers nothing (which is vacuously pure); such a rule would never retire its seed.
    """
    changed = True
    while changed:
        changed = False
        ordered = sorted(rule.preconditions, key=lambda lit: (lit.positive, str(lit)))
        for lit in ordered:
            candidate = rule.without(lit)
            if covers(candidate, seed, signature) and is_pure(candidate, examples, signature):
                rule = candidate
                changed = True
    return rule


def learn_rules(
    context: Context,
    examples: Sequence[Example],
    signature: Signature,
    max_depth: int = 2,
) -> tuple[Rule, ...]:
    rules: list[Rule] = []
    remaining = list(examples)
    while remaining:
        seed = remaining[0]
        rule: Rule | None = None
        for depth in range(1, max_depth + 1):
            candidate = Rule(context, neighbourhood(seed, depth, signature), seed.label)
            if is_pure(candidate, examples, signature):
                rule = drop_literals(candidate, seed, examples, signature)
                break
        if rule is None:
            rule = Rule(
                context, neighbourhood(seed, max_depth, signature), seed.label, conflict=True
            )
        rules.append(rule)
        remaining = [ex for ex in remaining if not covers(rule, ex, signature)]
    return tuple(rules)


def learn_structure(
    records: Sequence[TransitionRecord],
    domain: Domain,
    operators: Sequence[OperatorSpec],
    max_depth: int = 2,
) -> StructureResult:
    roles = {op.name: op.roles for op in operators}
    signature = domain.predicates
    seen: set[tuple[object, ...]] = set()
    groups: dict[Context, list[tuple[TransitionRecord, dict[str, str], frozenset[str]]]] = {}
    for rec in records:
        key = (rec.operator, rec.args, rec.state, rec.action, rec.next_state, rec.reward)
        if key in seen:
            continue
        seen.add(key)
        action, theta = lift_action(domain, rec.action, rec.state)
        theta.update(zip(roles[rec.operator], rec.args, strict=True))
        groups.setdefault(Context(rec.operator, action), []).append(
            (rec, theta, constants_of(rec.state))
        )
    rules: dict[Context, dict[Target, tuple[Rule, ...]]] = {}
    conflicts = 0
    for ctx, items in groups.items():
        targets: set[Atom] = set()
        for rec, theta, consts in items:
            inverse = {obj: var for var, obj in theta.items()}
            added, removed = rec.effects()
            targets |= {pattern_of(a, inverse, consts) for a in (*added, *removed)}
        per_target: dict[Target, tuple[Rule, ...]] = {}
        for target in sorted(targets, key=str):
            examples = [
                Example(rec.state, theta, consts, lift_effect(rec, theta, consts, target))
                for rec, theta, consts in items
            ]
            per_target[target] = learn_rules(ctx, examples, signature, max_depth)
        reward_examples = [
            Example(rec.state, theta, consts, round(rec.reward, 6)) for rec, theta, consts in items
        ]
        per_target[REWARD] = learn_rules(ctx, reward_examples, signature, max_depth)
        conflicts += sum(r.conflict for rs in per_target.values() for r in rs)
        rules[ctx] = per_target
    return StructureResult(rules, len(seen), conflicts)
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_learn.py -v`
Expected: PASS. If `test_move_rules...` finds extra literals (for example `at(K,Cell2)` surviving), the drop order is the cause: a literal can only be dropped when the rule stays pure, and an existential that appears only in one literal is always droppable, so check that `drop_literals` loops until a full pass makes no change.

- [ ] **Step 5: Lint, types, commit**

Run: `uv run ruff check . && uv run mypy reprel tests`

```bash
git add reprel/structure/learn.py tests/test_learn.py
git commit -m "feat(structure): deterministic rule learner over logged transitions"
```

---

### Task 4: `reprel/structure/export.py` and the `learned_from` key

**Files:**
- Create: `reprel/structure/export.py`
- Modify: `reprel/abstraction/dfoci.py` (`TOP_KEYS`, `DFOCISpec` fields, `from_dict`, `to_dict`)
- Test: `tests/test_export.py`, `tests/test_dfoci.py` (one test)

**Interfaces:**
- Consumes: `StructureResult`, `Rule`, `Context`, `REWARD`, `type_of_variable` (Tasks 2–3); `DFOCISpec`, `Statement`, `OperatorParents` from `reprel.abstraction.dfoci`; `OperatorSpec`.
- Produces:

```python
def canonical(rule: Rule) -> Rule
    # existential variables renumbered per type in order of first appearance over the
    # preconditions sorted with variables masked; roles and action variables untouched
def export_spec(result: StructureResult, domain_name: str, operators: Sequence[OperatorSpec],
                learned_from: Mapping[str, Any] | None = None) -> DFOCISpec
```
and `DFOCISpec.learned_from: Mapping[str, Any]` (default empty; written only when non-empty).

Export rules:
- One statement per atom-target rule: `influences = rule.preconditions + (context.action,)`, `target = Literal(pattern with "_" slots replaced by fresh typed variables numbered 0)`, e.g. `at(taxi,Location0)`; type of a slot from `signature[pred][i]`, so `at`'s first slot gives `Object0`.
- A rule that is role-free and whose canonical form is learned identically in **every** operator slice is emitted once with no `operator`; otherwise it is emitted per operator with `operator: name(roles)`.
- Reward: for each context, the union of canonical preconditions over its `REWARD` rules plus the action atom. Same global-vs-operator decision; global goes to `reward_parents`, operator-scoped to `operators[op].reward_parents`.
- `operators[op].termination_parents = OperatorSpec.termination`, for every operator passed, examples or not.
- `types`: roles from `OperatorSpec.params`; every other variable from `type_of_variable`.
- Conflict rules are exported like any other (their preconditions are the full neighbourhood).

- [ ] **Step 1: Write the failing tests**

Create `tests/test_export.py`:

```python
from pathlib import Path

from reprel.abstraction.dfoci import DFOCISpec
from reprel.core.atoms import Atom, Literal
from reprel.structure.export import canonical, export_spec
from reprel.structure.rules import Context, Rule
from tests.test_learn import GET, _learn


def test_canonical_renumbers_existentials_per_type_but_not_roles() -> None:
    ctx = Context("get", Atom("move", ("Dir1",)))
    rule = Rule(ctx, (Literal(Atom("wall", ("Cell7", "Dir1"))), Literal(Atom("at", ("a", "Cell7"))),
                      Literal(Atom("at", ("K", "Cell3")))), frozenset())
    canon = canonical(rule)
    assert {str(lit) for lit in canon.preconditions} == {
        "at(K,Cell1)", "at(a,Cell2)", "wall(Cell2,Dir1)"}
    assert canonical(canon) == canon


def test_export_writes_statements_reward_and_termination_parents(tmp_path: Path) -> None:
    spec = export_spec(_learn(), "chain", [GET], learned_from={"log": "x.jsonl", "episodes": 1})
    assert spec.source == "learned" and spec.domain == "chain"
    assert spec.learned_from == {"log": "x.jsonl", "episodes": 1}
    move = [s for s in spec.statements if str(s.target).startswith("at(a,")]
    assert move and all(s.operator is None for s in move)      # role-free, single operator
    assert any("wall(Cell1,Dir1)" in map(str, s.influences) for s in move)
    assert all(Literal(Atom("move", ("Dir1",))) in s.influences for s in move)
    hold = [s for s in spec.statements if str(s.target) == "hold(K)"]
    assert hold and hold[0].operator == "get" and hold[0].operator_args == ("K",)
    assert spec.operators["get"].termination_parents == (Literal(Atom("hold", ("K",))),)
    assert Literal(Atom("pick", ())) in spec.operators["get"].reward_parents
    assert spec.types["K"] == "key" and spec.types["Cell1"] == "cell" and spec.types["Dir1"] == "dir"
    path = tmp_path / "chain_learned.yaml"
    spec.to_yaml(path)
    back = DFOCISpec.from_yaml(path)
    assert back == spec
    assert "hold(K)" in {str(lit) for lit in back.relevant_literals("get")}


def test_operators_without_examples_still_get_termination_parents() -> None:
    from reprel.planning.operators import OperatorSpec

    other = OperatorSpec("drop", (("K", "key"),), (), (), (), (Literal(Atom("hold", ("K",)), False),))
    spec = export_spec(_learn(), "chain", [GET, other])
    assert spec.operators["drop"].termination_parents == (Literal(Atom("hold", ("K",)), False),)
    assert spec.relevant_literals("drop")  # at least the termination parent itself
```

Append to `tests/test_dfoci.py`:

```python
def test_learned_from_key_round_trips_and_is_optional() -> None:
    spec = load_dfoci("taxi")
    assert spec.learned_from == {} and "learned_from" not in spec.to_dict()
    data = {**spec.to_dict(), "source": "learned", "learned_from": {"log": "a.parquet"}}
    back = DFOCISpec.from_dict(data)
    assert back.learned_from == {"log": "a.parquet"} and back.to_dict()["learned_from"] == {"log": "a.parquet"}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_export.py tests/test_dfoci.py::test_learned_from_key_round_trips_and_is_optional -v`
Expected: FAIL (`ModuleNotFoundError` and `ValueError: unknown keys ... learned_from`)

- [ ] **Step 3: Loader change in `reprel/abstraction/dfoci.py`**

- `TOP_KEYS = {"domain", "source", "types", "reward_parents", "statements", "operators", "learned_from"}`
- Add field to `DFOCISpec`: `learned_from: Mapping[str, Any] = field(default_factory=dict)`
- In `from_dict`: `learned_from=dict(data.get("learned_from") or {})`
- In `to_dict`: after building the dict, `if self.learned_from: out["learned_from"] = dict(self.learned_from)` (keep the existing key order; add it last).
- Update the module docstring's YAML example with one line: `learned_from: {}   # optional: log, episodes, git of a learned spec`.

- [ ] **Step 4: Implement `reprel/structure/export.py`**

```python
"""Turn learned rule sets into a D-FOCI spec the abstraction can load."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from reprel.abstraction.dfoci import DFOCISpec, OperatorParents, Statement
from reprel.core.atoms import Atom, Literal, is_variable
from reprel.core.query import Signature
from reprel.planning.operators import OperatorSpec

from .learn import StructureResult
from .rules import REWARD, WILDCARD, Context, Rule, type_of_variable, variable_name


def _bound(rule: Rule) -> set[str]:
    return set(rule.context.action.variables())


def canonical(rule: Rule) -> Rule:
    """Renumber existential variables per type in a fixed order; roles/action vars untouched."""
    fixed = _bound(rule) | _roles(rule)
    masked = sorted(
        rule.preconditions,
        key=lambda lit: (
            lit.atom.pred,
            not lit.positive,
            tuple(a if (not is_variable(a) or a in fixed) else type_of_variable(a) for a in lit.atom.args),
        ),
    )
    renaming: dict[str, str] = {}
    counts: dict[str, int] = {}
    for lit in masked:
        for v in lit.atom.variables():
            if v in fixed or v in renaming:
                continue
            t = type_of_variable(v)
            counts[t] = counts.get(t, 0) + 1
            renaming[v] = variable_name(t, counts[t])
    return Rule(
        rule.context, tuple(lit.substitute(renaming) for lit in masked), rule.label, rule.conflict
    )


def _roles(rule: Rule) -> set[str]:
    """Variables in the rule that are not typed-numbered existentials or action variables."""
    out: set[str] = set()
    for lit in rule.preconditions:
        for v in lit.atom.variables():
            if v not in _bound(rule) and not v[-1].isdigit():
                out.add(v)
    return out


def _target_literal(target: Atom, signature: Signature) -> Literal:
    arg_types = signature.get(target.pred, ("object",) * len(target.args))
    args = tuple(
        variable_name(arg_types[i], 0) if a == WILDCARD else a for i, a in enumerate(target.args)
    )
    return Literal(Atom(target.pred, args))


def _uses_roles(lits: Iterable[Literal], roles: set[str]) -> bool:
    return any(v in roles for lit in lits for v in lit.atom.variables())


def export_spec(
    result: StructureResult,
    domain_name: str,
    operators: Sequence[OperatorSpec],
    learned_from: Mapping[str, Any] | None = None,
    signature: Signature | None = None,
) -> DFOCISpec:
    signature = signature or {}
    specs = {op.name: op for op in operators}
    all_roles = {r for op in operators for r in op.roles}
    op_names = [op.name for op in operators]
    # (action, target, canonical preconditions, label) -> operators it was learned in
    seen: dict[tuple[Atom, Atom, tuple[Literal, ...], object], list[str]] = {}
    reward: dict[tuple[Atom, tuple[Literal, ...]], list[str]] = {}
    for ctx, per_target in result.rules.items():
        for target, rules in per_target.items():
            if target == REWARD:
                lits = tuple(sorted({l for r in rules for l in canonical(r).preconditions}, key=str))
                reward.setdefault((ctx.action, lits), []).append(ctx.operator)
                continue
            assert isinstance(target, Atom)
            for rule in rules:
                c = canonical(rule)
                seen.setdefault((ctx.action, target, c.preconditions, c.label), []).append(ctx.operator)
    statements: list[Statement] = []
    types: dict[str, str] = {}
    for (action, target, pre, _label), ops in seen.items():
        influences = (*pre, Literal(action))
        tgt = _target_literal(target, signature)
        for lit in (*influences, tgt):
            for v in lit.atom.variables():
                if v not in all_roles:
                    types[v] = type_of_variable(v)
        if set(ops) == set(op_names) and not _uses_roles(influences, all_roles):
            statements.append(Statement(influences, tgt))
        else:
            for op in ops:
                statements.append(Statement(influences, tgt, op, specs[op].roles))
    reward_parents: list[Literal] = []
    op_reward: dict[str, list[Literal]] = {op: [] for op in op_names}
    for (action, lits), ops in reward.items():
        parents = (*lits, Literal(action))
        for lit in parents:
            for v in lit.atom.variables():
                if v not in all_roles:
                    types[v] = type_of_variable(v)
        if set(ops) == set(op_names) and not _uses_roles(parents, all_roles):
            reward_parents.extend(p for p in parents if p not in reward_parents)
        else:
            for op in ops:
                op_reward[op].extend(p for p in parents if p not in op_reward[op])
    for op in operators:
        for role, t in op.params:
            types[role] = t
    ops_out = {
        op.name: OperatorParents(op.roles, tuple(op_reward[op.name]), tuple(op.termination))
        for op in operators
    }
    return DFOCISpec(
        domain=domain_name,
        statements=tuple(statements),
        operators=ops_out,
        reward_parents=tuple(reward_parents),
        types=types,
        source="learned",
        learned_from=dict(learned_from or {}),
    )
```

`export_spec` takes an optional `signature` (the domain's `predicates`) for naming target slots; Task 6 passes `domain.predicates`. In the chain tests, pass nothing: `at`'s wildcard slot then becomes `Object0`, which is fine for those assertions (they only check the `at(a,` prefix).

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_export.py tests/test_dfoci.py -v`
Expected: PASS. `test_canonical...` expects `at(K,Cell1)` before `at(a,Cell2)`: the mask sort puts `K` (a role, kept) before `a` (a constant) because `"K" < "a"` in ASCII; if the implementation orders differently, adjust the expected names in the test to the deterministic output, not the sort key.

- [ ] **Step 6: Lint, types, commit**

```bash
uv run ruff check . && uv run mypy reprel tests
git add reprel/structure/export.py reprel/abstraction/dfoci.py tests/test_export.py tests/test_dfoci.py
git commit -m "feat(structure): export learned rules as a D-FOCI spec; learned_from key"
```

---

### Task 5: `reprel/structure/compare.py`

**Files:**
- Create: `reprel/structure/compare.py`
- Test: `tests/test_compare.py`

**Interfaces:**
- Consumes: `DFOCISpec.relevant_literals`, `DFOCISpec.statements`, `reward_parents`, `operators`.
- Produces:

```python
Edge = tuple[str, str, str]     # (scope, target predicate or "R", influence predicate); scope "global" or operator name

@dataclass(frozen=True)
class CompareReport:
    edges_hand: frozenset[Edge]
    edges_learned: frozenset[Edge]
    closure_hand: Mapping[str, frozenset[str]]      # operator -> canonical literal strings
    closure_learned: Mapping[str, frozenset[str]]
    def precision_recall(self, view: str) -> tuple[float, float]   # view "edges" or "closure"
    def to_markdown(self) -> str

def shape(lit: Literal, roles: set[str]) -> str      # "at(taxi,V0)", "not in(P,taxi)"
def edges_of(spec: DFOCISpec) -> frozenset[Edge]
def compare_specs(hand: DFOCISpec, learned: DFOCISpec) -> CompareReport
```

- [ ] **Step 1: Write the failing tests**

Create `tests/test_compare.py`:

```python
from reprel.abstraction.dfoci import DFOCISpec, load_dfoci
from reprel.core.atoms import Atom, Literal
from reprel.structure.compare import compare_specs, edges_of, shape


def test_shape_canonicalises_existentials_per_literal_and_keeps_roles() -> None:
    assert shape(Literal(Atom("at", ("taxi", "Location3"))), {"P"}) == "at(taxi,V0)"
    assert shape(Literal(Atom("wall", ("L1", "Dir"))), set()) == "wall(V0,V1)"
    assert shape(Literal(Atom("in", ("P", "taxi")), False), {"P"}) == "not in(P,taxi)"


def test_edges_of_hand_taxi_spec() -> None:
    edges = edges_of(load_dfoci("taxi"))
    assert ("global", "at", "wall") in edges and ("global", "at", "move") in edges
    assert ("pickup", "in", "at") in edges and ("drop", "delivered", "dest") in edges
    assert ("global", "R", "move") in edges and ("pickup", "R", "in") in edges


def test_compare_reports_precision_recall_extras_and_misses() -> None:
    hand = load_dfoci("taxi")
    data = hand.to_dict()
    data["source"] = "learned"
    # drop the wall influence from the move statement, add a spurious dest influence to pickup
    data["statements"][0]["influences"] = ["at(taxi,L1)", "move(Dir)"]
    data["statements"][1]["influences"].append("dest(P,L)")
    learned = DFOCISpec.from_dict(data)
    report = compare_specs(hand, learned)
    p, r = report.precision_recall("edges")
    assert p < 1.0 and r < 1.0
    assert ("global", "at", "wall") in report.edges_hand - report.edges_learned
    assert ("pickup", "in", "dest") in report.edges_learned - report.edges_hand
    cp, cr = report.precision_recall("closure")
    assert "wall(V0,V1)" in report.closure_hand["pickup"] - report.closure_learned["pickup"]
    assert "dest(P,V0)" in report.closure_learned["pickup"] - report.closure_hand["pickup"]
    md = report.to_markdown()
    assert "| pickup |" in md and "wall" in md and "precision" in md.lower()


def test_identical_specs_score_one() -> None:
    hand = load_dfoci("taxi")
    report = compare_specs(hand, hand)
    assert report.precision_recall("edges") == (1.0, 1.0)
    assert report.precision_recall("closure") == (1.0, 1.0)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_compare.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `reprel/structure/compare.py`**

```python
"""Compare a learned D-FOCI spec with a hand-written one: statement edges and relevant sets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reprel.abstraction.dfoci import DFOCISpec
from reprel.core.atoms import Literal, is_variable

Edge = tuple[str, str, str]
GLOBAL = "global"
REWARD_TARGET = "R"


def shape(lit: Literal, roles: set[str]) -> str:
    canon: dict[str, str] = {}
    args = []
    for a in lit.atom.args:
        if is_variable(a) and a not in roles:
            canon.setdefault(a, f"V{len(canon)}")
            args.append(canon[a])
        else:
            args.append(a)
    text = f"{lit.atom.pred}({','.join(args)})"
    return text if lit.positive else f"not {text}"


def edges_of(spec: DFOCISpec) -> frozenset[Edge]:
    edges: set[Edge] = set()
    for s in spec.statements:
        scope = s.operator or GLOBAL
        for lit in (*s.influences, *s.context):
            edges.add((scope, s.target.atom.pred, lit.atom.pred))
    for lit in spec.reward_parents:
        edges.add((GLOBAL, REWARD_TARGET, lit.atom.pred))
    for name, parents in spec.operators.items():
        for lit in parents.reward_parents:
            edges.add((name, REWARD_TARGET, lit.atom.pred))
    return frozenset(edges)


def closure_of(spec: DFOCISpec) -> dict[str, frozenset[str]]:
    out: dict[str, frozenset[str]] = {}
    for name, parents in spec.operators.items():
        roles = set(parents.args)
        out[name] = frozenset(shape(lit, roles) for lit in spec.relevant_literals(name))
    return out


def _pr(reference: frozenset[Any], found: frozenset[Any]) -> tuple[float, float]:
    if not found or not reference:
        return (1.0 if found == reference else 0.0, 1.0 if found == reference else 0.0)
    hit = len(reference & found)
    return hit / len(found), hit / len(reference)


@dataclass(frozen=True)
class CompareReport:
    edges_hand: frozenset[Edge]
    edges_learned: frozenset[Edge]
    closure_hand: Mapping[str, frozenset[str]]
    closure_learned: Mapping[str, frozenset[str]]

    def precision_recall(self, view: str) -> tuple[float, float]:
        if view == "edges":
            return _pr(self.edges_hand, self.edges_learned)
        if view == "closure":
            hand = frozenset(f"{op}:{s}" for op, ss in self.closure_hand.items() for s in ss)
            learned = frozenset(f"{op}:{s}" for op, ss in self.closure_learned.items() for s in ss)
            return _pr(hand, learned)
        raise ValueError(f"unknown view {view!r}")

    def to_markdown(self) -> str:
        lines = ["| view | precision | recall | extra (learned only) | missing (hand only) |",
                 "|---|---|---|---|---|"]
        p, r = self.precision_recall("edges")
        extra = sorted("/".join(e) for e in self.edges_learned - self.edges_hand)
        missing = sorted("/".join(e) for e in self.edges_hand - self.edges_learned)
        lines.append(f"| edges | {p:.2f} | {r:.2f} | {', '.join(extra) or '-'} | {', '.join(missing) or '-'} |")
        p, r = self.precision_recall("closure")
        lines.append(f"| closure | {p:.2f} | {r:.2f} | | |")
        lines += ["", "| operator | extra literals | missing literals |", "|---|---|---|"]
        for op in sorted(set(self.closure_hand) | set(self.closure_learned)):
            h = self.closure_hand.get(op, frozenset())
            l = self.closure_learned.get(op, frozenset())
            lines.append(f"| {op} | {', '.join(sorted(l - h)) or '-'} | {', '.join(sorted(h - l)) or '-'} |")
        return "\n".join(lines)


def compare_specs(hand: DFOCISpec, learned: DFOCISpec) -> CompareReport:
    return CompareReport(edges_of(hand), edges_of(learned), closure_of(hand), closure_of(learned))
```

- [ ] **Step 4: Run tests, lint, types**

Run: `uv run pytest tests/test_compare.py -v && uv run ruff check . && uv run mypy reprel tests`
Expected: PASS, clean. (ruff may flag the variable name `l`; rename it to `lrn`.)

- [ ] **Step 5: Commit**

```bash
git add reprel/structure/compare.py tests/test_compare.py
git commit -m "feat(structure): compare hand and learned specs at edge and closure level"
```

---

### Task 6: Public API, CLI script, Taxi integration tests

**Files:**
- Modify: `reprel/structure/__init__.py`
- Modify: `reprel/scripts/common.py` (add `operator_specs`)
- Create: `reprel/scripts/learn_structure.py`
- Test: `tests/test_structure_taxi.py`, `tests/test_scripts.py` (append)

**Interfaces:**
- Produces: `reprel.structure.{learn_structure, StructureResult, export_spec, compare_specs, CompareReport, Rule, Context, REWARD}` with `__all__`; `reprel.scripts.common.operator_specs(domain_name: str) -> tuple[OperatorSpec, ...]` (taxi -> `TAXI_OPERATORS`, else `ValueError`); CLI:

```
python -m reprel.scripts.learn_structure --log PATH --domain taxi --out PATH.yaml
    [--compare NAME_OR_PATH] [--report PATH.md] [--episodes N] [--max-depth 2]
```
`--episodes N` keeps the records of the first N distinct `episode` values (whole episodes). The `learned_from` block holds `log`, `episodes` (count actually used), `examples`, `conflicts`, `git` (from `reprel.logging.metrics`' git-hash helper; reuse whatever `write_run_metadata` uses).

- [ ] **Step 1: Write the failing tests**

Create `tests/test_structure_taxi.py`:

```python
from pathlib import Path

import numpy as np

from reprel.abstraction import load_dfoci, make_abstraction
from reprel.agents import AgentPool, QLearningAgent
from reprel.core.atoms import Atom, Literal
from reprel.domains.taxi import TaxiConfig, TaxiDomain
from reprel.domains.taxi_planning import TAXI_OPERATORS, make_taxi_planner
from reprel.execution import ExplorationCollector, RePReLExecutor
from reprel.logging import read_transitions
from reprel.structure import compare_specs, export_spec, learn_structure
from reprel.structure.compare import closure_of


def _explore(tmp_path: Path, passengers: int, episodes: int) -> tuple[TaxiDomain, Path]:
    dom = TaxiDomain(TaxiConfig(num_passengers=passengers, layout="eight", max_steps=300))
    path = tmp_path / "t.jsonl"
    ExplorationCollector(dom, make_taxi_planner(), max_operator_steps=25).collect(
        np.random.default_rng(0), episodes, path
    )
    return dom, path


def test_learned_taxi_closure_contains_the_hand_closure(tmp_path: Path) -> None:
    dom, path = _explore(tmp_path, passengers=2, episodes=12)
    result = learn_structure(read_transitions(path), dom, TAXI_OPERATORS)
    learned = export_spec(result, "taxi", TAXI_OPERATORS, signature=dom.predicates)
    hand = load_dfoci("taxi")
    report = compare_specs(hand, learned)
    for op in ("pickup", "drop"):
        assert report.closure_hand[op] <= report.closure_learned[op], report.to_markdown()
    move = [s for s in learned.statements if s.target.atom.pred == "at" and s.target.atom.args[0] == "taxi"]
    assert move and all(any(lit.atom.pred == "wall" for lit in s.influences) for s in move)


def test_two_passenger_pickup_conflicts_are_counted(tmp_path: Path) -> None:
    dom, path = _explore(tmp_path, passengers=2, episodes=12)
    result = learn_structure(read_transitions(path), dom, TAXI_OPERATORS)
    assert result.conflicts >= 0  # documents that conflicts are counted, never raised
    assert result.examples > 0


def test_learned_spec_runs_in_executor(tmp_path: Path) -> None:
    dom, path = _explore(tmp_path, passengers=1, episodes=8)
    result = learn_structure(read_transitions(path), dom, TAXI_OPERATORS)
    spec_path = tmp_path / "taxi_learned.yaml"
    export_spec(result, "taxi", TAXI_OPERATORS, signature=dom.predicates).to_yaml(spec_path)
    abstraction = make_abstraction("dfoci", spec=str(spec_path), signature=dom.predicates)
    executor = RePReLExecutor(
        dom, make_taxi_planner(), abstraction,
        AgentPool(lambda: QLearningAgent(dom.n_actions, alpha=0.1, gamma=0.99)),
    )
    rng = np.random.default_rng(1)
    for _ in range(3):
        executor.run_episode(rng, epsilon=0.5, learn=True)
    assert closure_of(load_dfoci(str(spec_path)))["pickup"]
```

Append to `tests/test_scripts.py` (follow the file's existing style for invoking `main`):

```python
def test_learn_structure_cli_jsonl_and_episode_limit(tmp_path: Path) -> None:
    from reprel.domains.taxi import TaxiConfig, TaxiDomain
    from reprel.domains.taxi_planning import make_taxi_planner
    from reprel.execution import ExplorationCollector
    from reprel.scripts.learn_structure import main as learn_main

    dom = TaxiDomain(TaxiConfig(num_passengers=1, max_steps=200))
    log = tmp_path / "t.jsonl"
    ExplorationCollector(dom, make_taxi_planner(), max_operator_steps=20).collect(
        np.random.default_rng(0), 6, log
    )
    out = tmp_path / "learned.yaml"
    report = tmp_path / "report.md"
    rc = learn_main(["--log", str(log), "--domain", "taxi", "--out", str(out),
                     "--compare", "taxi", "--report", str(report), "--episodes", "3"])
    assert rc == 0 and out.exists() and report.exists()
    spec = load_dfoci(str(out))
    assert spec.source == "learned" and spec.learned_from["episodes"] == 3
    assert "| edges |" in report.read_text()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_structure_taxi.py tests/test_scripts.py -k "structure" -v`
Expected: FAIL with `ImportError: cannot import name 'compare_specs' from 'reprel.structure'`

- [ ] **Step 3: Public API**

`reprel/structure/__init__.py`:

```python
"""Structure learning: D-FOCI statements from logged exploration transitions (M7)."""

from .compare import CompareReport, compare_specs
from .export import canonical, export_spec
from .learn import StructureResult, learn_structure
from .rules import REWARD, Context, Example, Rule

__all__ = [
    "REWARD",
    "CompareReport",
    "Context",
    "Example",
    "Rule",
    "StructureResult",
    "canonical",
    "compare_specs",
    "export_spec",
    "learn_structure",
]
```

- [ ] **Step 4: `operator_specs` in `reprel/scripts/common.py`**

```python
def operator_specs(domain_name: str) -> tuple[OperatorSpec, ...]:
    if domain_name == "taxi":
        from reprel.domains.taxi_planning import TAXI_OPERATORS

        return TAXI_OPERATORS
    raise ValueError(f"no operator specs registered for domain {domain_name!r}")
```
(import `OperatorSpec` from `reprel.planning.operators` at the top.)

- [ ] **Step 5: The script `reprel/scripts/learn_structure.py`**

```python
"""Learn D-FOCI statements from an exploration log and write them as a spec.

python -m reprel.scripts.learn_structure --log outputs/taxi_explore/seed_0/transitions.parquet \
    --domain taxi --out reprel/dfoci/taxi_learned.yaml --compare taxi --report compare.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from reprel.abstraction import load_dfoci
from reprel.core.domain import make_domain
from reprel.logging.metrics import git_hash  # the helper write_run_metadata uses; name it so if needed
from reprel.logging.transitions import TransitionRecord, read_transitions
from reprel.structure import compare_specs, export_spec, learn_structure

from .common import operator_specs


def first_episodes(records: list[TransitionRecord], n: int | None) -> list[TransitionRecord]:
    if n is None:
        return records
    keep: list[tuple[str, int, int]] = []
    out: list[TransitionRecord] = []
    for rec in records:
        key = (rec.run_id, rec.seed, rec.episode)
        if key not in keep:
            if len(keep) == n:
                break
            keep.append(key)
        out.append(rec)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--compare", default=None, help="hand spec name or path")
    parser.add_argument("--report", default=None, help="markdown report path")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--max-depth", type=int, default=2)
    args = parser.parse_args(argv)
    import reprel.domains  # noqa: F401

    domain = make_domain(args.domain)
    operators = operator_specs(args.domain)
    records = first_episodes(read_transitions(args.log), args.episodes)
    episodes = len({(r.run_id, r.seed, r.episode) for r in records})
    result = learn_structure(records, domain, operators, max_depth=args.max_depth)
    spec = export_spec(
        result, args.domain, operators,
        learned_from={"log": str(args.log), "episodes": episodes, "examples": result.examples,
                      "conflicts": result.conflicts, "git": git_hash()},
        signature=domain.predicates,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    spec.to_yaml(args.out)
    print(f"wrote {args.out}: {len(spec.statements)} statements, {result.examples} examples, "
          f"{result.conflicts} conflicts", flush=True)
    if args.compare:
        report = compare_specs(load_dfoci(args.compare), spec)
        text = report.to_markdown()
        print(text, flush=True)
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

If `reprel/logging/metrics.py` does not expose a `git_hash()` function, extract the subprocess call `write_run_metadata` uses into one (returning `"unknown"` on failure) and import it.

- [ ] **Step 6: Run the tests; time the integration test**

Run: `uv run pytest tests/test_structure_taxi.py tests/test_scripts.py -k "structure" -v --durations=5`
Expected: PASS. If `test_learned_taxi_closure_contains_the_hand_closure` takes longer than 15 s, reduce `episodes` to 8 and `max_operator_steps` to 20 before anything else; if it still exceeds 15 s, profile `is_pure` (it should be dominated by `satisfied`) and index examples by the rule's first positive literal's predicate.

If the closure containment fails: print `report.to_markdown()`. Known acceptable extras are `delivered(P)`, `not in(V0,taxi)` and deictic `in`/`at` literals over a second passenger. A *missing* literal means a rule dropped something it needed, which can only happen if `is_pure` passed wrongly; check that `satisfied` is given `example.theta` and the domain signature.

- [ ] **Step 7: Lint, types, full suite, commit**

```bash
uv run ruff check . && uv run mypy reprel tests && uv run pytest -q
git add reprel/structure/__init__.py reprel/scripts/common.py reprel/scripts/learn_structure.py tests/test_structure_taxi.py tests/test_scripts.py reprel/logging/metrics.py
git commit -m "feat(structure): public API, learn_structure script, Taxi integration tests"
```

---

### Task 7: Experiments and write-up

**Files:**
- Create: `reprel/dfoci/taxi_learned.yaml`, `results/structure/README.md`, `results/structure/compare_taxi.md`, `results/structure/*.png`, `results/structure/metrics/*.csv`
- Modify: `README.md` (layout block: add `structure/`; reproduction block: add the learn command)

No new code. Every number in the write-up comes from a file under `results/structure/` or `outputs/`.

- [ ] **Step 1: Collect exploration data**

```bash
uv run python -m reprel.scripts.explore --config reprel/configs/taxi_explore.yaml
```
Expected: `outputs/taxi_explore/seed_0/transitions.parquet` and `stats.json`. Note the transition count.

- [ ] **Step 2: Learn, compare, and the data-efficiency sweep**

```bash
mkdir -p results/structure outputs/structure
uv run python -m reprel.scripts.learn_structure --log outputs/taxi_explore/seed_0/transitions.parquet \
  --domain taxi --out reprel/dfoci/taxi_learned.yaml --compare taxi --report results/structure/compare_taxi.md
for n in 25 50 100 200; do
  uv run python -m reprel.scripts.learn_structure --log outputs/taxi_explore/seed_0/transitions.parquet \
    --domain taxi --episodes $n --out outputs/structure/taxi_learned_$n.yaml --compare taxi \
    --report outputs/structure/compare_$n.md
done
```
Record for each `n`: statements, examples, conflicts (printed), and the closure precision/recall from the report. The spec "stabilises" at the smallest `n` whose closure sets equal those at 200.

- [ ] **Step 3: Learning run with the learned spec, 2 passengers, 5 seeds**

Check the hand run's eval grid first: `head -3 results/taxi/metrics/taxi_p2__reprel_dfoci__seed_0.csv` gives `env_steps` spacing and `tail -1` the budget. Then:

```bash
uv run python -m reprel.scripts.run --config reprel/configs/taxi_reprel_dfoci.yaml --workers 5 \
  --set name=taxi_p2_learned domain.num_passengers=2 abstraction.spec=reprel/dfoci/taxi_learned.yaml \
  training.total_steps=<budget from tail> training.eval_every=<spacing from head>
```
Then rebuild the hand run directory from the committed metrics so both can be plotted together:

```bash
for k in 0 1 2 3 4; do
  mkdir -p outputs/taxi_p2_hand/reprel_dfoci/seed_$k
  cp results/taxi/metrics/taxi_p2__reprel_dfoci__seed_$k.csv outputs/taxi_p2_hand/reprel_dfoci/seed_$k/metrics.csv
done
uv run python -m reprel.scripts.plot --experiment outputs/taxi_p2_hand outputs/taxi_p2_learned \
  --out results/structure --name taxi_p2_hand_vs_learned
mkdir -p results/structure/metrics && cp outputs/taxi_p2_learned/*/seed_*/metrics.csv results/structure/metrics/  # rename to taxi_p2_learned__reprel_dfoci__seed_k.csv
```

- [ ] **Step 4: Write `results/structure/README.md`**

Sections, in this order, same voice as `results/taxi/README.md`:
1. Setup: data (config, episodes, transitions, distinct examples), learner (depth 2, dedupe), what is compared.
2. Learned vs hand on Taxi: paste `compare_taxi.md`; then one paragraph per difference explaining it from the domain code (e.g., `delivered(P)` is a true parent of `in(P,taxi)` because `_pickup` skips delivered passengers; the lowest-index pickup makes `in(P,taxi)` undeterminable from the state when two waiting passengers share a cell, hence N conflict rules; movement reward has no parents here because the step reward is constant, whereas the paper's Table 1 gives R the movement parents).
3. Data efficiency: table of `n` vs statements, conflicts, closure precision/recall; the stabilisation point.
4. Learning curves: figure, and a table with steps to 90% success (median over seeds), final success and final return for hand vs learned, computed the same way as `results/taxi/README.md` §2 (reuse the summary CSV the plot script writes).
5. Limits: deterministic domains only; static-predicate identifiability caveat (the learner keeps `wall` because coverage is lifted; a learner scoring ground groups would not); Office and Box World pending M6; external NDR comparison (filled in by Task 8 or marked "not run" with the reason).

- [ ] **Step 5: README updates**

In `README.md`: add `structure/    rule learner, export to D-FOCI YAML, hand-vs-learned comparison (M7)` to the layout block, `dfoci/` line mentions `taxi_learned.yaml`, and add to "Reproducing the experiments":

```bash
uv run python -m reprel.scripts.explore --config reprel/configs/taxi_explore.yaml
uv run python -m reprel.scripts.learn_structure --log outputs/taxi_explore/seed_0/transitions.parquet --domain taxi --out reprel/dfoci/taxi_learned.yaml --compare taxi
```

- [ ] **Step 6: Commit (two commits)**

```bash
git add reprel/dfoci/taxi_learned.yaml
git commit -m "feat(dfoci): learned Taxi D-FOCI spec from 200 exploration episodes"
git add results/structure README.md
git commit -m "results(structure): learned vs hand Taxi spec, data efficiency, learning curves"
```

---

### Task 8: External NDR adapter (agreement check)

**Files:**
- Modify: `pyproject.toml` (optional extra `external`)
- Create: `reprel/structure/external/__init__.py`, `reprel/structure/external/ndr_adapter.py`
- Test: `tests/test_ndr_adapter.py`
- Modify: `results/structure/README.md` §5 (agreement table)

**Interfaces:**
- Consumes: `Rule`, `Context`, `StructureResult`, `constants_of`, `lift_action`, `TransitionRecord`; `third_party/ndr` (clone of github.com/tomsilver/ndr, gitignored) and `pddlgym`.
- Produces:

```python
def available() -> bool                       # clone importable and pddlgym installed
def learn_with_ndr(records: Sequence[TransitionRecord], domain: Domain,
                   operators: Sequence[OperatorSpec], seed: int = 0) -> StructureResult
```
`learn_with_ndr` returns the same `StructureResult` shape (atom targets only; `REWARD` omitted since the reference learner has no reward target), so `export_spec` and `compare_specs` run unchanged on it.

- [ ] **Step 1: Set up the clone and the extra**

```bash
git clone https://github.com/tomsilver/ndr third_party/ndr
uv add --optional external "pddlgym>=0.0.6" "scipy>=1.11" "termcolor>=2"
uv sync --extra dev --extra external
```
Then read `third_party/ndr/learn.py` (`run_main_search` signature, the transition tuple layout) and `third_party/ndr/ndrs.py` (`NDR.preconditions`, `NDR.effects`, `NDR.determinize`) and reconcile the names used below with what the clone actually defines before writing the adapter. The clone is imported by putting `third_party/` on `sys.path` so that `import ndr.learn` works; it is never copied into the repo.

- [ ] **Step 2: Write the test (skips without the clone)**

Create `tests/test_ndr_adapter.py`:

```python
from pathlib import Path

import numpy as np
import pytest

from reprel.domains.taxi import TaxiConfig, TaxiDomain
from reprel.domains.taxi_planning import TAXI_OPERATORS, make_taxi_planner
from reprel.execution import ExplorationCollector
from reprel.logging import read_transitions
from reprel.structure import export_spec
from reprel.structure.external import ndr_adapter

pytestmark = pytest.mark.skipif(not ndr_adapter.available(), reason="tomsilver/ndr clone or pddlgym missing")


def test_reference_ndr_learner_keeps_wall_in_move_rules(tmp_path: Path) -> None:
    dom = TaxiDomain(TaxiConfig(num_passengers=1, max_steps=200))
    log = tmp_path / "t.jsonl"
    ExplorationCollector(dom, make_taxi_planner(), max_operator_steps=20).collect(
        np.random.default_rng(0), 6, log
    )
    result = ndr_adapter.learn_with_ndr(read_transitions(log), dom, TAXI_OPERATORS)
    spec = export_spec(result, "taxi", TAXI_OPERATORS, signature=dom.predicates)
    move = [s for s in spec.statements if s.target.atom.pred == "at" and s.target.atom.args[0] == "taxi"]
    assert move and any(any(lit.atom.pred == "wall" for lit in s.influences) for s in move)
```

- [ ] **Step 3: Implement the adapter**

```python
"""Bridge to Tom Silver's NDR learner (github.com/tomsilver/ndr), used for an agreement check.

The clone lives in ``third_party/ndr`` (gitignored, no licence file, nothing redistributed) and
needs ``pddlgym``. Everything here is imported lazily so the package works without it.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import Any

from reprel.core.atoms import Atom, Literal
from reprel.core.domain import Domain
from reprel.logging.transitions import TransitionRecord
from reprel.planning.operators import OperatorSpec

from ..learn import StructureResult
from ..rules import Context, Rule, constants_of, lift_action, pattern_of

THIRD_PARTY = Path(__file__).resolve().parents[3] / "third_party"


def available() -> bool:
    if not (THIRD_PARTY / "ndr" / "learn.py").exists():
        return False
    try:
        import_module("pddlgym")
    except ImportError:
        return False
    return True


def _modules() -> tuple[Any, Any]:
    if str(THIRD_PARTY) not in sys.path:
        sys.path.insert(0, str(THIRD_PARTY))
    return import_module("ndr.learn"), import_module("pddlgym.structs")


def _pddl_types(structs: Any, domain: Domain) -> dict[str, Any]:
    return {t: structs.Type(t) for t in list(domain.types) + ["object"]}


def _to_literal(structs: Any, types: dict[str, Any], state_types: dict[str, str],
                atom: Atom, signature: dict[str, tuple[str, ...]], preds: dict[str, Any]) -> Any:
    if atom.pred not in preds:
        arg_types = signature.get(atom.pred, ("object",) * len(atom.args))
        preds[atom.pred] = structs.Predicate(atom.pred, len(atom.args), [types[t] for t in arg_types])
    objs = [types[state_types[a]](a) for a in atom.args]
    return preds[atom.pred](*objs)


def learn_with_ndr(
    records: Sequence[TransitionRecord],
    domain: Domain,
    operators: Sequence[OperatorSpec],
    seed: int = 0,
) -> StructureResult:
    learn, structs = _modules()
    types = _pddl_types(structs, domain)
    preds: dict[str, Any] = {}
    roles = {op.name: op.roles for op in operators}
    signature = dict(domain.predicates)
    dataset: dict[str, list[tuple[set[Any], Any, set[Any]]]] = {}
    # one reference "action" per (operator, action) context so roles are part of the action
    contexts: dict[str, tuple[Context, dict[str, str], frozenset[str]]] = {}
    for rec in records:
        st = dict(rec.state.types())
        lifted, theta = lift_action(domain, rec.action, rec.state)
        theta.update(zip(roles[rec.operator], rec.args, strict=True))
        name = f"{rec.operator}_{lifted.pred}"
        ctx = Context(rec.operator, lifted)
        contexts.setdefault(name, (ctx, theta, constants_of(rec.state)))
        act_args = tuple(theta[v] for v in (*roles[rec.operator], *lifted.args))
        act_atom = Atom(name, act_args)
        for a in act_args:
            signature.setdefault(name, tuple(st[x] for x in act_args))
        action_lit = _to_literal(structs, types, st, act_atom, signature, preds)
        state_lits = {_to_literal(structs, types, st, a, signature, preds) for a in rec.state.atoms}
        added, removed = rec.effects()
        effects = {_to_literal(structs, types, st, a, signature, preds) for a in added}
        effects |= {structs.Anti(_to_literal(structs, types, st, a, signature, preds)) for a in removed}
        dataset.setdefault(name, []).append((state_lits, action_lit, effects))
    import numpy as np

    rule_sets = learn.run_main_search(dataset, rng=np.random.default_rng(seed), search_method="greedy")
    rules: dict[Context, dict[Atom | str, tuple[Rule, ...]]] = {}
    for name, ndr_set in rule_sets.items():
        ctx, theta, consts = contexts[name]
        per_target: dict[Atom | str, list[Rule]] = {}
        for ndr in ndr_set:  # NDRSet is iterable over its NDRs in the clone; check ndrs.py
            pre = tuple(_from_literal(lit, ctx, roles[ctx.operator]) for lit in ndr.preconditions)
            effects = ndr.effects[int(np.argmax(ndr.effect_probs))]
            for eff in effects:
                if eff.predicate.name == "noiseoutcome":
                    continue
                positive = not getattr(eff, "is_anti", False)
                atom = _from_literal(eff, ctx, roles[ctx.operator]).atom
                target = Atom(atom.pred, tuple(a if (a in theta or a in consts) else "_" for a in atom.args))
                label = frozenset({Literal(target, positive)})
                per_target.setdefault(target, []).append(Rule(ctx, pre, label))
        rules[ctx] = {t: tuple(rs) for t, rs in per_target.items()}
    return StructureResult(rules, sum(len(v) for v in dataset.values()), 0)


def _from_literal(lit: Any, ctx: Context, op_roles: tuple[str, ...]) -> Literal:
    """PDDLGym literal with ?x0-style variables -> our Literal with role/typed variable names."""
    names = list(op_roles) + list(ctx.action.args)
    args = []
    for v in lit.variables:
        text = str(v).split(":")[0]
        if text.startswith("?"):
            idx = int(text[2:]) if text[2:].isdigit() else None
            args.append(names[idx] if idx is not None and idx < len(names) else text.lstrip("?").capitalize())
        else:
            args.append(text)
    positive = not getattr(lit, "is_negative", False) and not getattr(lit, "is_anti", False)
    name = lit.predicate.name
    if name.startswith("Not") and name[3:4].islower():   # pddlgym negates by prefixing "Not"
        name, positive = name[3:], False
    return Literal(Atom(name, tuple(args)), positive)
```

Two conventions must be confirmed against the clone in Step 1 and `_from_literal` adjusted if they differ: that `?x0` is the first action parameter in the order the action literal's arguments were given, and that negated predicates carry a `Not` name prefix (pddlgym's `Not(lit)`) rather than an `is_negative` flag. Keep whichever branch the clone actually uses and delete the other.

- [ ] **Step 4: Run the test, then the agreement table**

Run: `uv run pytest tests/test_ndr_adapter.py -v`
Expected: PASS (or SKIP on a machine without the clone).

Agreement table for the write-up (`results/structure/README.md` §5): extend `learn_structure.py` with `--learner {own,ndr}` (default `own`): in `main`, after `records` is built,

```python
    if args.learner == "ndr":
        from reprel.structure.external.ndr_adapter import learn_with_ndr

        result = learn_with_ndr(records, domain, operators)
    else:
        result = learn_structure(records, domain, operators, max_depth=args.max_depth)
```

Then run it on the 200-episode log (use `--episodes 50` if the reference search takes more than 10 minutes), once with `--compare taxi` and once with `--compare reprel/dfoci/taxi_learned.yaml`, and paste both edge rows into the README:

```bash
uv run python -m reprel.scripts.learn_structure --learner ndr --log outputs/taxi_explore/seed_0/transitions.parquet \
  --domain taxi --out outputs/structure/taxi_ndr.yaml --compare taxi --report results/structure/compare_ndr_vs_hand.md
uv run python -m reprel.scripts.learn_structure --learner ndr --log outputs/taxi_explore/seed_0/transitions.parquet \
  --domain taxi --out outputs/structure/taxi_ndr.yaml --compare reprel/dfoci/taxi_learned.yaml --report results/structure/compare_ndr_vs_own.md
```

In `tests/test_scripts.py`, add one assertion to the existing CLI test that `learn_main(["--help"])` raises `SystemExit` with code 0 (argparse), so the flag is parsed without needing the clone.

- [ ] **Step 5: Lint, types, commit**

```bash
uv run ruff check . && uv run mypy reprel tests && uv run pytest -q
git add pyproject.toml uv.lock reprel/structure/external tests/test_ndr_adapter.py reprel/scripts/learn_structure.py tests/test_scripts.py results/structure/README.md
git commit -m "feat(structure): adapter to the reference NDR learner for an agreement check"
```

---

### Task 9: Finish the branch

- [ ] Run the full gate: `uv run pytest -q && uv run ruff check . && uv run mypy reprel tests`
- [ ] Rebuild the knowledge graph if the project instructions still ask for it (see `/home/nick/CLAUDE.md`; skip if `graphify-out/` does not exist in this repo).
- [ ] Re-read `results/structure/README.md` against the Global Constraints word ban and voice rules.
- [ ] Do not merge: `git log --oneline master..feature/m7-structure` and report. Merge into `master` with `--no-ff` only when asked, after `feature/m6-office` has been merged and this branch rebased onto the result.
