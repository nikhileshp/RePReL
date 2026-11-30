# Verifier-driven refinement of operator abstractions — plan

Status: proposed, awaiting approval. No code has been written.
Revision 2 (2026-11-30): restructured to be domain-independent. Revision 1 was built around
Taxi's untargeted `pickup`; that result is now a case study (Part C).
Supersedes `plan/2026-11-29-dbn-abstraction-and-verification.md`.
Base branch: `dynamic_abstraction` (at `bdb71a6`). Feature branch: `feature/abstraction-refinement`.

**Goal.** For any domain in the repository and any operator: an LLM writes a DBN, a verifier
tests the abstraction it implies against the simulator, and the counterexamples go back to the
LLM, which revises the DBN until the subtask's reward, termination and next key are predictable
from the key. What could not be fixed, and what it cost, are reported. An automatic
add-and-prune loop over the same verifier is the baseline (revised 2026-11-30).

**Approach.** Three parts. Part A is the core and knows no domain. Part B is one adapter per
domain: Taxi, then Office World. Part C is the Taxi case study on ungrounded actions. Nodes are
generated from the operator and the predicate signature by rule. A sampling verifier finds
pairs of states with one key and different outcomes and names the hidden node responsible. A
refinement loop adds and prunes nodes (A6, the baseline); the LLM-driven loop revises the DBN
from counterexamples in its prompt (A9, the method). Violations whose two sides disagree about an object that
is not the operator's are an exception set, handled by a policy.

**Stack.** Python 3.11+, uv, numpy, pyyaml, pytest, ruff, mypy strict. No new dependencies.

**Spec.** `plan/2026-10-06-reprel-design-spec.md` and this document.

## Global constraints

- `uv run pytest`, `uv run ruff check .` and `uv run mypy reprel tests` pass before every commit.
- Frozen dataclasses for configuration; type hints throughout; files of 200 to 400 lines.
- No global RNG: every function that samples takes an explicit `numpy.random.Generator`.
- `Domain.step` stays pure. No domain's dynamics, actions or rewards are modified. Taxi's
  `reset` gains one option, off by default (C2).
- **Defaults reproduce current outputs byte for byte.** With no new config key set,
  `metrics.csv` and the transition log for a fixed seed equal those of `bdb71a6`. The golden
  files are written at `bdb71a6`, before anything else, and must still match after B0.
- **Part A is domain-free.** No Part A file imports `reprel.domains` or any module under it, and
  none contains a domain's predicate, object or action name. A test enforces this (A0).
- Conventional Commits with the scopes in use, plus the new scope `verification`.
- No AI attribution in commits or files.
- Results that contradict the paper or the expectations below are reported, not tuned away.

## What is known before starting

1. The hand-written Taxi abstraction is not model-irrelevant with 2 or more passengers: 11 to
   26 of 1320 `pickup` cells have more than one outcome (superseded plan, section 0).
2. `Generate/dbn/pickup.yaml`, built from an LLM response, induces the same partition as the
   hand-written Taxi spec on random rollouts (257, 266 and 266 keys for 1, 2 and 3 passengers).
3. `Generate/prompts/initial_prompt.txt` describes a different Taxi from the repository's (B1).
4. `origin/feature/m6-office` adds Office World and Box World, is 9 commits ahead, and merges
   into this branch without conflicts (checked with `git merge-tree`).
5. Office World, read from that branch, differs from Taxi in ways the core must absorb:
   - `at` is static for items and dynamic for the agent, so "static" cannot be a property of a
     predicate alone;
   - `coffee` has two cells, so `at(X, L)` is not single-valued;
   - there are only movement actions, and entering a cell sets `with(item)` for whatever item
     is there, so every action can affect an object the operator is not about;
   - the terminating step of `deliver(X)` always sets `with(office)`, which is such an object;
   - the +100 reward and `done` depend on the whole task goal, hence on other items.

## Review focus

Conditions that are easy to get wrong. Each has a test in the task named.

1. A perturbed state that is invalid or out of scope is skipped and counted, never reported as
   a violation. A5.
2. A vacuous pass: an abstraction that hides nothing rejects every pair; the report says
   `vacuous` and does not pass. A5.
3. A hidden node that was never contrasted is listed as `fixed`, `no_groundings` or
   `never_contrasted`, so a pass cannot be read as coverage. A5.
4. A DBN edge that names an unknown node, or points from Next to Now, is an error naming the
   edge. A3.
5. A stochastic domain given to the exact verifier or solver is detected by stepping 200
   state-action samples twice with different seeds, and refused. A5, A7.
6. With `fail_on_precondition_break`, repeated failures are bounded by `max_replans` and the
   episode still ends at `domain.max_steps`. A1.
7. An argument slot typed `object` is expanded over concrete types, and the taxi's or agent's
   location does not end up inside an "other" node. A2.
8. A step that touches another object identically on both sides of a pair is not an exception.
   A7.
9. A violation is classified on the minimal pair that reproduces it, not on the sampled pair.
   A5.

---

# Part A — core

Tests for Part A use only the synthetic domains of A0.

## A0: synthetic domains and the domain-free rule

**Files:** create `tests/synthetic_domains.py`, `tests/test_core_domain_free.py`.

Three small domains, each with a planner and an adapter:

| Name | Purpose |
|---|---|
| `Switches` | one role type; a grounded action per object; a hidden variable that matters can be planted |
| `Grabber` | one ungrounded action that affects the lowest-numbered object in reach; an `object`-typed slot; one predicate static for one type and dynamic for another |
| `Noisy` | `step` uses `rng` |

- [ ] `test_core_domain_free`: for every file listed under Part A, fail if it imports
  `reprel.domains` or contains any predicate, object or action name of a registered domain.
  One exemption, named in the test: `reprel/scripts/common.py`, the existing wiring module,
  which already imports `reprel.domains` to fill the registries and picks a planner by domain
  name. The new scripts reach domains only through it and the adapter registry.
- [ ] Commit: `test: synthetic domains and the domain-free check for the core`.

## A1: `precondition_holds` and `subtask_step`

Revision 1's Tasks 1 and 2, unchanged.

**Files:** modify `reprel/planning/operators.py`, `reprel/execution/executor.py`,
`reprel/execution/__init__.py`, `reprel/config.py`; create `reprel/execution/subtask.py`; tests
`tests/test_operators.py`, `tests/test_subtask.py`, `tests/test_execution.py`,
`tests/test_config.py`.

**Produces:**

```python
OperatorInstance.precondition_holds(self, state: State, *, signature: Signature | None = None) -> bool

@dataclass(frozen=True)
class SubtaskSemantics:
    reward: str = "env"                        # "env": env reward + tR. "intrinsic": step_cost + tR
    step_cost: float = -0.1                    # used only when reward == "intrinsic"
    fail_on_precondition_break: bool = False
    failure_reward: float | None = None        # None: the negative of the terminal reward

@dataclass(frozen=True)
class SubtaskOutcome:
    next_state: State
    env_reward: float
    reward: float
    terminated: bool
    failed: bool             # not terminated, option on, precondition false in next_state
    done: bool
    @property
    def terminal(self) -> bool: ...            # terminated or failed or done

def subtask_step(domain: Domain, op: OperatorInstance, state: State, action: Action,
                 rng: np.random.Generator,
                 semantics: SubtaskSemantics = SubtaskSemantics()) -> SubtaskOutcome
```

`ExecutorConfig` and `ExecutorSettings` gain four flat fields with the defaults above:
`subtask_reward`, `step_cost`, `fail_on_precondition_break`, `failure_reward`. On `failed` the
executor counts a subtask failure and takes the existing timeout branch. `env_return` always
sums `env_reward`.

**Reward on a failed step (decided 2026-11-30, revised the same day).** The subtask reward
keeps today's form, environment reward plus a terminal reward, so that returns stay comparable
with the flat and hierarchical baselines. The terminal reward is `terminal_reward` (positive)
when the subtask completes and `failure_reward` (negative) when it fails. On a failed step the
learner therefore receives `env_reward + failure_reward`; the environment's reward is kept, not
replaced. `failure_reward` is the negative of `terminal_reward` unless a config sets it
otherwise (the field's default becomes `None`, meaning "negate the terminal reward"); it is
inert while the option is off. In Taxi the failing step is paid +10 by the environment, so the
Taxi configs that turn the option on set `terminal_reward: 11.0` (not the 10.0 of the existing
configs), giving a failure reward of -11 and a net of -1 on the failing step, equal to the
illegal-action penalty. 20.0 is the accepted alternative (net -10). The existing configs keep
10.0 and are untouched. The `intrinsic` reward mode stays in the core, off by default.

- [ ] First, at `bdb71a6`: write `tests/data/golden_p2_seed0.parquet` and
  `golden_p2_seed0_metrics.csv` (`reprel_dfoci`, 2 passengers, seed 0, 20,000 steps).
- [ ] Tests: `precondition_holds` true and false cases; `subtask_step` reward and flags under
  `env` and `intrinsic`; `failed` only with the option on.
- [ ] Test: on a failed step under `env`, `reward == env_reward + failure_reward`, and
  `env_reward` is reported unchanged.
- [ ] Test: default settings reproduce both golden files exactly.
- [ ] Test (review focus 6): option on, an agent that always takes a failing action: the episode
  ends, `replans <= max_replans`, `env_steps <= domain.max_steps`.
- [ ] Test: config accepts the four keys and rejects an unknown `subtask_reward`.
- [ ] Commit: `feat(planning): add OperatorInstance.precondition_holds`,
  `refactor(execution): compute subtask outcomes in subtask_step`,
  `feat(execution): optional intrinsic subtask reward and failure on precondition break`.

## A2: node generation by rule

**Files:** modify `reprel/core/domain.py`; create `reprel/abstraction/nodes.py`; test
`tests/test_nodes.py`.

**Produces:**

```python
Domain.static_predicates: ClassVar[frozenset[str]] = frozenset()

@dataclass(frozen=True)
class Node:
    name: str                          # canonical: the pattern as text, e.g. "at(Q,L)"
    label: str                         # the prompt's spelling; equals name unless mapped
    kind: str                          # "global" | "role" | "other" | "action" | "reward" | "terminated"
    pattern: Atom | None
    other_vars: tuple[str, ...] = ()   # variables that must not bind a role object
    free_vars: tuple[str, ...] = ()
    static: bool = False

@dataclass(frozen=True)
class NodeSet:
    operator: str
    roles: tuple[str, ...]
    now: tuple[Node, ...]
    next: tuple[Node, ...]
    def get(self, text: str) -> Node           # by name or label, ignoring whitespace
    def state_nodes(self) -> tuple[Node, ...]  # non-static Now nodes without `action`

def observed_slot_types(states: Iterable[State],
                        predicates: Mapping[str, tuple[str, ...]]
                        ) -> Mapping[tuple[str, int], tuple[str, ...]]

def generate_nodes(spec: OperatorSpec, predicates: Mapping[str, tuple[str, ...]],
                   objects: Mapping[str, str], *,
                   static: frozenset[str] = frozenset(),
                   slot_types: Mapping[tuple[str, int], tuple[str, ...]] | None = None,
                   labels: Mapping[str, str] | None = None) -> NodeSet
```

Rule, applied to each predicate in declaration order. For each argument slot, the choices are:

1. the slot's type is the type of one or more operator parameters: each such role, in parameter
   order, then one "other" variable (`Q`, or `Q_<type>` when the operator has roles of several
   types);
2. otherwise, the slot's type has exactly one object in `objects`: that object, as a constant;
3. otherwise: one free variable named after the type.

A slot typed `object`, or any type that has subtypes, is first expanded into the concrete types
in `slot_types[(pred, index)]`, and each is handled by rules 1 to 3. One node per element of the
product over slots. Kind: `other` if the node has an other variable, else `role` if it has a
role, else `global`. A predicate in `static` gives Now nodes marked `static` and no Next node.
`action` is added to Now, `reward` and `terminated` to Next.

Order: global, role, other, then static nodes, each in predicate declaration order; then
`action`. `labels` maps canonical names to the prompt's spelling and may contain nothing else;
a key that is not a generated name is an error.

`static_predicates` is the only way a domain declares staticness. A predicate that is static
for some argument types and not others is not declared; its nodes get Next nodes, and the
verifier later reports the unchanging ones as `fixed` (A5).

- [ ] Tests on `Switches` and `Grabber`: the generated nodes, kinds and order; an operator with
  two roles of one type; an operator with roles of two types.
- [ ] Test (review focus 7): an `object` slot expands to one node per observed type, and a
  singleton type becomes a constant in a `global` node.
- [ ] Test, the partition invariant: under an injective binding, every ground atom of 500 valid
  states matches exactly one Now node.
- [ ] Test: an `object` slot with no entry in `slot_types` is an error naming the predicate and
  slot; an unknown key in `labels` is an error.
- [ ] Commit: `feat(abstraction): generate lifted nodes from operator and signature`.

## A3: from a DBN to a state key

Split into four sub-steps. Each has its own tests and its own commit, and the next one does not
start until the checks of the previous one pass (`pytest`, `ruff`, `mypy`).

### A3a: DBN type and loader

**Files:** create `reprel/abstraction/dbn.py`; test `tests/test_dbn.py`.

```python
@dataclass(frozen=True)
class DBN:
    nodes: NodeSet
    parents: Mapping[str, frozenset[str]]       # Next node name -> Now node names (canonical)

def load_dbn(path: str | Path, nodes: NodeSet) -> DBN
```

`load_dbn` reads the `parents` object of the JSON that `Generate/edges_to_dbn.py` writes,
accepting names or labels. It checks form only, not whether the edges are right. Errors, each
naming the offending text and listing the valid names: an unknown node; a key that is not a
Next node; a parent that is not a Now node; an `operator` that differs from `nodes.operator`.

- [ ] Tests (review focus 4): one per error, asserting the message contains the bad text and
  the valid names; a well-formed file loads; labels and names both accepted.
- [ ] Commit: `feat(abstraction): DBN type and loader`.

**Done when:** a hand-written DBN for `Switches` loads, and each of the four malformed variants
is rejected with a message naming the edge.

### A3b: closure (which nodes are kept)

**Files:** modify `reprel/abstraction/dbn.py`; test `tests/test_dbn.py`.

```python
DBN.kept(self, max_depth: int | None = None) -> frozenset[str]
```

Start from the parents of `reward` and `terminated`; repeatedly add the parents of the Next
node with the same name as each kept node; stop at a fixpoint or after `max_depth` rounds.
`action` is followed but not returned. This is the unrolling of the two-slice DBN, computed
without building the unrolled graph.

- [ ] Tests: a chain `a -> b -> c -> reward` gives `{c}`, `{b, c}`, `{a, b, c}` at depths 0, 1,
  2 and `{a, b, c}` at the fixpoint; a cycle terminates; a node with no path to `reward` or
  `terminated` is not kept; `action` is never returned.
- [ ] Commit: `feat(abstraction): DBN closure`.

**Done when:** the kept sets of the hand-written `Switches` DBN at each depth equal the sets
worked out by hand in the test.

### A3c: `nodes` abstraction (kept set to key)

**Files:** create `reprel/abstraction/node_abstraction.py`; modify
`reprel/abstraction/__init__.py`; test `tests/test_node_abstraction.py`.

```python
@register_abstraction("nodes")
class NodeAbstraction(Abstraction):
    def __init__(self, kept: Mapping[str, frozenset[str]], node_sets: Mapping[str, NodeSet], *,
                 signature: Signature | None = None) -> None
    def with_kept(self, operator: str, kept: frozenset[str]) -> NodeAbstraction
```

`abstract`: the atoms of the state that match a kept node's pattern under the operator's
binding, with role objects renamed to `?role`. An other variable never matches a role object.
Other objects keep their names (open: a names-erased variant, see Decisions).

- [ ] Tests: the key for a known state and grounded operator equals a key written out by hand;
  two groundings of one operator in mirrored states give the same key; an other pattern does
  not match the role object; keeping an other node separates two states that differ only in
  another object; `with_kept` returns a new object and leaves the original unchanged.
- [ ] Commit: `feat(abstraction): nodes abstraction`.

**Done when:** on `Switches` and `Grabber`, keys computed for hand-picked states match the
hand-written expectations.

### A3d: wiring into runs

**Files:** modify `reprel/config.py`, `reprel/scripts/common.py`; tests `tests/test_config.py`,
`tests/test_common.py`.

`CONDITIONS` gains `reprel_dbn`; `build_runner` generates the node sets from the planner's
operators, a reset state's objects and the domain's signature, and loads
`<path>/<operator>.json` for every operator. Config:
`abstraction: {name: nodes, path: Generate/dbn/<domain>}`.

- [ ] Tests: the config accepts `reprel_dbn` and the `nodes` abstraction block; a missing
  operator file is an error naming the operator; with no new key set, the golden files of A1
  still match.
- [ ] Commit: `feat(scripts): reprel_dbn condition`.

**Done when:** the three tests pass. The first full training run under `reprel_dbn` is in B1,
because it needs a domain's DBN files.

## A4: domain adapter and state perturber

**Purpose.** The verifier needs pairs of states with one key that differ in something hidden.
This step builds what manufactures the second state of each pair. It compares nothing.

**Running example.** Operator `pickup(p2)`; the key keeps the taxi's cell and passenger 2's
facts; everything about passenger 1 is hidden. Base state: taxi at A, passenger 2 waiting at B,
passenger 1 waiting at C.

- *Donor.* Take another recorded state (the donor) and copy its hidden facts into the base.
  With a donor in which passenger 1 waits at A, the result is: taxi at A, passenger 2 at B
  (both from the base), passenger 1 at A (from the donor). Named after a transplant: the base
  keeps its kept part and receives the donor's hidden part.
- *Edit.* No second state. Change one hidden fact to another allowed value: passenger 1 from
  depot C to depot D. The allowed values come from the adapter.
- *Collision.* An edit whose new value is chosen to coincide with something in the key:
  passenger 1 moved onto the taxi's cell or onto passenger 2's depot.

Every proposal then goes through the adapter's `is_valid`; rejected ones are dropped and
counted. Each survivor carries the set of hidden nodes that changed.

**Produces (whole step):**

```python
class DomainAdapter(Protocol):
    def is_valid(self, state: State) -> bool
    def argument_values(self, state: State, pred: str, index: int) -> Sequence[str]
    def describe(self, state: State) -> str

class EnumerableAdapter(DomainAdapter, Protocol):
    def enumerate_states(self) -> Iterator[State]

def register_adapter(domain: str) -> Callable[[A], A]      # A = Callable[[Domain], DomainAdapter]
def make_adapter(domain: Domain) -> DomainAdapter

@dataclass(frozen=True)
class Perturbation:
    state: State
    kind: str                           # "donor" | "edit" | "collision"
    changed: frozenset[str]             # hidden node names whose atoms differ from the base

class Perturber(Protocol):
    def perturb(self, state: State, op: OperatorInstance, hidden: Sequence[Node],
                kept: Sequence[Node], rng: np.random.Generator, n: int) -> Iterator[Perturbation]

def transplant(state: State, donor: State, op: OperatorInstance,
               nodes: Sequence[Node]) -> State

class DefaultPerturber:
    def __init__(self, adapter: DomainAdapter,
                 pool: Sequence[tuple[State, OperatorInstance]]) -> None
```

An adapter may also define `slot_types` and `perturber(pool) -> Perturber`; when the last is
absent, `DefaultPerturber` is used.

### A4a: adapter protocol and registry

**Files:** create `reprel/verification/__init__.py`, `reprel/verification/adapter.py`; modify
`tests/synthetic_domains.py` (adapters for the toy domains); test `tests/test_adapter.py`.

- [ ] Tests: `make_adapter` returns the registered adapter; an unregistered domain is an error
  naming the domain and the registered ones; the toy adapters' `is_valid` accepts every state
  reached in 200 random steps and rejects three hand-built contradictory states.
- [ ] Commit: `feat(verification): adapter protocol and registry`.

**Done when:** the toy adapters are registered and their `is_valid` agrees with the hand-built
cases.

### A4b: transplant and donor proposals

**Files:** create `reprel/verification/perturb.py`; test `tests/test_perturb.py`.

`transplant` returns `state` with the atoms matching `nodes` (under `op`'s binding) removed and
the donor's matching atoms added. Donors for a base recorded under operator instance `op` are
drawn only from pool entries recorded under the same instance (decided 2026-11-30), so a donor
never comes from a different stage of an episode. A donor proposal transplants all hidden
nodes, or a random non-empty subset.

- [ ] Tests: `transplant` changes only atoms of the named nodes and never an atom of a role
  object's kept node; the result equals the base on every kept node; `changed` is exactly the
  set of nodes whose atoms differ; a donor recorded under another instance is never used; with
  no eligible donor, no donor proposal is made and the shortage is counted.
- [ ] Commit: `feat(verification): transplant and donor proposals`.

**Done when:** on `Grabber`, donor proposals for a hand-picked base equal the hand-written
expected states.

### A4c: edits, collisions, filter and counts

**Files:** modify `reprel/verification/perturb.py`; test `tests/test_perturb.py`.

- **edit:** for one grounding of one hidden node, replace the values of its free variables with
  values from `argument_values`, or toggle the atom if it has none;
- **collision:** an edit whose new value is one a kept node currently holds.

`DefaultPerturber.perturb` mixes the three kinds, drops whatever `is_valid` rejects, and records
proposals and accepted proposals per kind and per node. All randomness comes from the `rng`
argument.

- [ ] Tests: every yielded state is valid; a hidden node whose range has one value gets no
  edit; a collision with a kept node's value is produced when it is valid; the same seed gives
  the same sequence; an adapter that supplies `perturber` is used in place of the default.
- [ ] Commit: `feat(verification): edits, collisions and default perturber`.

**Done when:** all three kinds appear for `Grabber`, and the per-kind counts add up to the
number of proposals.

### A4: caveats and edge conditions

- **`is_valid` is trusted.** Too lax: the verifier reports violations on impossible states.
  Too strict: real cases are never tested and the pass is weaker than it looks. It is
  hand-written per domain and is the main entry point of domain knowledge.
- **Legal is not the same as reachable.** A state can obey every rule of the environment and
  still never occur under the planner in use (a lower-index passenger still waiting while a
  later passenger's operator runs). `is_valid` has to state such setup assumptions, or the
  verifier will test those states. The same-instance donor rule removes the most common source.
- **Single edits can contradict other facts** (a passenger delivered and also waiting). These
  are caught by `is_valid` and show up as rejected proposals; a high rejection rate for a node
  means edits are a poor source for it, not that it is safe.
- **Small donor pools.** Restricting donors to the same operator instance shrinks the pool.
  The count of bases with no eligible donor is reported; edits and collisions still apply.
- **A node that cannot vary** (one object, one value) gets no proposals. A5 reports it as
  `fixed` or `no_groundings`; it is not evidence that the node is irrelevant in a larger
  problem.
- **Predicates with several true atoms for one object** (Office: `coffee` at two cells). An
  edit replaces one grounding; a transplant replaces all of the node's atoms together.
- **Nothing hidden.** If the abstraction keeps every node, no proposal can be made. A5 reports
  this as vacuous.
- **Role objects and kept nodes are never altered**, and static nodes are never perturbed.
- **States with different object sets** cannot be transplanted into one another; the pool comes
  from one problem size, and a mismatch is an error.

## A5: verifier, attribution, coverage, reports

**Purpose.** For one operator and one abstraction, find pairs of states with one key that
behave differently, name the hidden node responsible, and say how well each hidden node was
tested.

**Procedure for one operator.**

1. Take the explored (state, instance) pairs, collected once per `Verifier`.
2. For each, ask the perturber for states that differ only in hidden nodes.
3. Skip a proposal that is not in scope: `op.precondition_holds` must be true. No reference to
   the planner.
4. Skip a pair whose two keys differ. The claim under test is "states the abstraction calls
   the same behave the same", so only same-key pairs are evidence. This filter discards
   nothing when the abstraction was built from the node list; it matters for `none` and
   `dfoci`, which are checked with `kept=None` (every non-static node treated as hidden).
5. For every primitive action, call `subtask_step` on both states with generators built from
   the same seed, and compare `reward`, `terminal`, and, when neither side is terminal, the
   next key. Any difference is a violation.
6. Attribute the violation and store the minimal pair.
7. Fill in coverage and apply the pass rule.

**Produces (whole step):**

```python
@dataclass
class Counters:
    verifier_calls: int = 0
    explore_steps: int = 0
    test_steps: int = 0
    attribution_steps: int = 0
    @property
    def simulator_steps(self) -> int: ...

def explored_states(domain: Domain, planner: Planner, rng: np.random.Generator, episodes: int,
                    counters: Counters, max_operator_steps: int = 50
                    ) -> list[tuple[State, OperatorInstance]]

def is_deterministic(domain: Domain, samples: Sequence[tuple[State, Action]]) -> bool

def attribute(base: State, other: State, changed: frozenset[str],
              retest: Callable[[State, State], bool], apply: Callable[[frozenset[str]], State | None]
              ) -> tuple[tuple[str, ...], State]        # responsible nodes, minimal other state

@dataclass(frozen=True)
class Counterexample:
    operator: str; args: tuple[str, ...]; action: str
    state_a: State; state_b: State               # the minimal pair
    outcome_a: SubtaskOutcome; outcome_b: SubtaskOutcome
    differs_in: tuple[str, ...]                  # of "reward", "terminal", "next_key"
    responsible: tuple[str, ...]                 # node names
    in_exception_set: bool                       # filled by A7; False before
    def to_text(self, describe: Callable[[State], str]) -> str

@dataclass(frozen=True)
class OperatorReport:
    operator: str
    kept: tuple[str, ...]; hidden: tuple[str, ...]
    base_states: int; abstract_states: int
    pairs_tested: int; pairs_rejected: int; out_of_scope: int
    proposals: int; invalid_proposals: int
    violations: int; exception_violations: int
    contrasted: Mapping[str, int]     # hidden node -> clean same-key pairs differing in it
    bound: Mapping[str, float]        # hidden node -> 95% upper bound on its violation rate
    coverage: Mapping[str, str]       # hidden node -> "covered" | "under_sampled" | "fixed"
                                      #                | "no_groundings" | "never_contrasted"
    vacuous: bool
    counters: Counters
    counterexamples: tuple[Counterexample, ...]
    @property
    def passed(self) -> bool: ...     # no acted-on violation, not vacuous, base_states > 0,
                                      # and no hidden node under_sampled or never_contrasted
    @property
    def sound(self) -> bool: ...      # passed and exception_violations == 0

class Verifier:
    def __init__(self, domain: Domain, planner: Planner, adapter: DomainAdapter,
                 node_sets: Mapping[str, NodeSet], semantics: SubtaskSemantics, *,
                 pairs: int = 2000, per_state: int = 4, explore_episodes: int = 100,
                 max_violation_rate: float = 0.01, seed: int = 0) -> None
    def verify(self, spec: OperatorSpec, abstraction: Abstraction,
               kept: frozenset[str] | None = None) -> OperatorReport
```

### A5a: counters, state collection, determinism check

**Files:** create `reprel/verification/counters.py`, `reprel/verification/sources.py`; test
`tests/test_sources.py`.

`explored_states` runs episodes in which the planner chooses the operator and a uniformly
random agent chooses primitive actions, with `max_operator_steps` per operator, and records
each (state, active instance). `is_deterministic` steps each sample twice with different seeds
and compares.

- [ ] Tests: every recorded state satisfies its instance's precondition; `explore_steps` equals
  the number of `step` calls made by a counting wrapper; `is_deterministic` is true for
  `Switches` and false for `Noisy`.
- [ ] Commit: `feat(verification): counters and explored-state source`.

**Done when:** state collection on `Switches` returns states for every operator and the step
count matches the wrapper.

### A5b: pairing and comparison

**Files:** create `reprel/verification/verifier.py`; test `tests/test_verification.py`.

`Verifier.verify` implementing procedure steps 1 to 5, returning raw violating pairs. Refuses a
domain for which `is_deterministic` is false, with a `ValueError` saying why.

- [ ] Tests: a planted hidden variable in `Switches` gives violations and the correct set gives
  none; invalid and out-of-scope proposals are counted and give no violation (review focus 1);
  pairs with different keys are counted as rejected; two terminal outcomes with different next
  states are not a violation; `Noisy` raises (review focus 5); `test_steps` matches a counting
  wrapper.
- [ ] Commit: `feat(verification): sampling verifier`.

**Done when:** on `Switches` the verifier separates the correct kept set from one missing the
planted variable.

### A5c: attribution and the minimal pair

**Files:** create `reprel/verification/attribution.py`; modify `verifier.py`; test
`tests/test_attribution.py`.

For each node in `changed`, transplant only that node into the base and re-test with the same
action; every node that reproduces the violation alone is responsible. If none does, delta-debug
`changed` to a minimal subset. The counterexample stores the minimal pair, and all later
classification uses it. A subset whose transplant is invalid is skipped.

- [ ] Tests: the planted node is named; two nodes that are only jointly responsible are both
  named; a sampled pair differing in two nodes of which one suffices is stored as the one-node
  pair (review focus 9); an invalid subset is skipped; `attribution_steps` matches a wrapper.
- [ ] Commit: `feat(verification): attribution of violations to nodes`.

**Done when:** every counterexample on the toy domains names exactly the nodes planted.

### A5d: coverage and the pass rule

**Files:** create `reprel/verification/report.py`; modify `verifier.py`; test
`tests/test_report.py`.

Coverage per hidden node: `fixed` when every argument range has one value in every base state;
`no_groundings` when no object fits; `never_contrasted` when it had groundings and ranges but no
tested pair differed in it; `under_sampled` or `covered` by the criterion in "A5 addition"
below. `vacuous` when nothing is hidden. `passed` as defined in the type above.

- [ ] Tests (review focus 2, 3): each coverage status; an abstraction that keeps everything is
  `vacuous` and does not pass; an operator with no base states does not pass; the two tests
  listed under "A5 addition".
- [ ] Commit: `feat(verification): coverage and pass criterion`.

**Done when:** each status is produced by a hand-built case and no case with thin evidence
reports `passed`.

### A5e: reports and the command

**Files:** modify `reprel/verification/report.py`; create `reprel/scripts/verify.py`; test
`tests/test_verify_script.py`.

`Counterexample.to_text` via the adapter's `describe`. A held-out pass repeats the run with
`seed + 10_007` and is reported beside the first. Every call to `verify` adds one to
`counters.verifier_calls`.

`python -m reprel.scripts.verify --config CFG [--out DIR]` resolves the adapter by domain name,
writes `report.json` (with the sampling scheme, seeds and thresholds), and exits 0 when every
operator passes, 1 otherwise, 2 on an invalid config or DBN.

- [ ] Tests: the three exit codes; `report.json` round-trips; `counters.simulator_steps` equals
  the wrapper's total over a whole run.
- [ ] Commit: `feat(scripts): verify`.

**Done when:** the command run on a toy config writes a report whose numbers match a direct
call.

### A5: caveats and edge conditions

- **The rollout policy shapes the base states.** Perturbation varies the hidden part freely;
  the kept part comes only from rollouts. A random agent rarely completes subtasks, so
  late-episode states and the operators that occur late are thin. `base_states` and
  `abstract_states` per operator make this visible. Open: mix in a competent agent.
- **An operator never seen in rollouts** has no base states and does not pass.
- **Few same-key pairs.** If perturbation rarely yields a valid, in-scope state, `pairs` is not
  reached; the report gives the number actually tested and the bound follows from it.
- **Cost.** Each tested pair costs two simulator steps per primitive action; attribution adds
  two steps per re-test. The counters separate the three sources.
- **After termination the next key is not compared**, since the learner bootstraps from nothing
  there. One side terminal and the other not is already a violation.
- **Joint causes.** A violation may need two hidden nodes to change together; attribution then
  names both, and the loop will add both.
- **Attribution can fail** when every reducing transplant is invalid. The counterexample then
  keeps the full `changed` set as responsible and is marked as not minimal.
- **A pass is relative** to the sampling scheme, the legal-state check, the precondition scope
  and the problem size used. It is a bound, not a proof (see "A5 addition").
- **Problem size.** With one object of a type, "other" nodes have no groundings and cannot be
  tested. A pass at that size says nothing about larger problems.
- **A wrongly declared static predicate** has no Next node and is never perturbed, so its
  changes would go unchecked. Open: a guard that fails if a declared-static predicate is seen
  to change in the explored states.
- **Reward comparison** is exact up to a tolerance of 1e-9; domains are deterministic, so equal
  inputs give equal arithmetic.

### A5 addition (2026-11-30): what a pass is allowed to claim

A sampled pass is a statistical statement, not a proof, and the report says so in numbers. For
each operator, and for each hidden node separately, the report gives the number of contrasted
pairs `n` (same key, that node differing, both states valid) and, when no violation was found,
the one-sided 95% upper bound on the violation rate, `1 - 0.05 ** (1 / n)` (about `3 / n`).
The bound is with respect to the sampling distribution (rollout states and the perturber's
proposals), which the report names. A node gets a pass only if its bound is at or below
`max_violation_rate` (config, default 0.01, so about 300 contrasted pairs); below that it is
reported as `under_sampled`, not as passed. Where the adapter can enumerate states, the exact
check replaces the bound.

**Caveats on the criterion.**

- *Sampling distribution.* The bound holds for states drawn the way the verifier draws them
  (rollout states plus the perturber's proposals). It says nothing about states that scheme
  never produces.
- *Deterministic transitions.* When the transition function is known to be deterministic, one
  step from each state of a pair is its complete outcome, so a pair is settled by a single
  comparison and the bound above applies as written. Every domain in this plan is
  deterministic; the verifier checks this by stepping sampled state-action pairs twice with
  different seeds (review focus 5).
- *Stochastic transitions.* A single step is then one draw from a distribution, and two states
  can differ by chance. Each pair needs many draws from both sides and a two-sample test on
  reward, termination and next key, and the number of tests needs a multiple-comparison
  correction. Cost grows by the number of draws per pair, and small differences in rare
  outcomes need very many draws to detect. This is out of scope here: the verifier refuses a
  stochastic domain and says why.
- *Thresholds.* The 95% level and the 1% rate are defaults chosen for this plan, not derived.

- [ ] Test: with 10 clean pairs the node is `under_sampled`; with 300 it passes and the bound
  printed is `1 - 0.05 ** (1 / 300)`.
- [ ] Test: one violation among any number of pairs is a failure regardless of the bound.

## A6: refinement loop (baseline)

**Role (2026-11-30).** This automatic loop is the baseline against which the LLM-driven
refinement of A9 is compared. It needs no LLM after the starting set.

**Purpose.** Starting from any kept set, use the verifier to repair it: add the nodes that
counterexamples blame, then remove the nodes that turn out not to be needed.

**Produces (whole step):**

```python
@dataclass(frozen=True)
class RefineStep:
    action: str                         # "add" | "prune" | "keep" | "skip"
    node: str
    reason: str                         # e.g. "violation", "no new violation", "under_sampled"
    counterexample: Counterexample | None
    counters: Counters                  # cumulative when the step was taken

@dataclass(frozen=True)
class RefineResult:
    operator: str
    initial: frozenset[str]
    grown: frozenset[str]                               # after the add phase
    final: frozenset[str]                               # pruned in generation order
    final_by_order: Mapping[str, frozenset[str]]        # order name -> pruned set
    order_invariant: bool                               # the sets agree
    partition_invariant: bool                           # the groupings of explored states agree
    steps: tuple[RefineStep, ...]
    residual: tuple[Counterexample, ...]
    counters: Counters
    report: OperatorReport

def refine(verifier: Verifier, spec: OperatorSpec, initial: frozenset[str], *,
           policy: ExceptionPolicy = ExceptionPolicy("never"),
           prune_orders: int = 3, seed: int = 0, max_iters: int = 50) -> RefineResult
```

### A6a: add phase

**Files:** create `reprel/verification/refine.py`; test `tests/test_refine.py`.

Verify the current set. Take the first counterexample the policy says to act on and add its
responsible nodes. Repeat until the verifier returns none. Counterexamples the policy leaves
alone are recorded as `skip` and form the residual. Before A7 exists every counterexample has
`in_exception_set == False`, so every one is acted on.

- [ ] Tests on `Switches`: from the empty set the loop reaches a set containing the planted
  node; from a correct set it adds nothing; a jointly responsible pair is added in one step;
  `max_iters` reached raises with the last counterexample in the message.
- [ ] Commit: `feat(verification): refinement add phase`.

**Done when:** from the empty set on `Switches`, `grown` contains the planted node and the
verifier reports no acted-on violation for it.

### A6b: pruning in one order

**Files:** modify `reprel/verification/refine.py`; test `tests/test_refine.py`.

For each node of the current set, in the given order: remove it and verify. Drop it if the
verifier reports no new violation of the category the policy acts on; otherwise put it back.
A violation that is only in the exception set and would be left alone does not keep the node.
A node is dropped only on sufficient evidence: its coverage after removal must be `covered`,
`fixed` or `no_groundings`. If it is `under_sampled` or `never_contrasted` it is kept, with
that reason recorded in the step.

- [ ] Tests on `Switches`: from the full set, pruning reaches the planted minimal set; a needed
  node is kept with the counterexample attached; a node that could not be contrasted is kept
  with reason `never_contrasted`.
- [ ] Commit: `feat(verification): pruning`.

**Done when:** from both the empty set and the full set on `Switches`, the result is the
planted minimal set.

### A6c: several orders and the comparison

**Files:** modify `reprel/verification/refine.py`; test `tests/test_refine.py`.

Pruning is run from `grown` under `prune_orders` orders (at least 3): generation order, its
reverse, and seeded shuffles for the rest. `final` is the result for generation order;
`final_by_order` holds all of them; `order_invariant` says whether they agree as sets;
`partition_invariant` says whether they group the explored states identically, since two
different sets can induce the same grouping.

- [ ] Tests: `prune_orders=1` is rejected as below the minimum; a toy domain with two
  interchangeable variables gives `order_invariant is False` and `partition_invariant is True`;
  one with two different valid minimal sets that group states differently gives both false.
- [ ] Commit: `feat(verification): multi-order pruning`.

**Done when:** the interchangeable-variable case is reported as "different sets, same
partition".

### A6d: step record, cost and the command

**Files:** modify `reprel/verification/refine.py`; create `reprel/scripts/refine.py`; test
`tests/test_refine_script.py`.

Every add, prune, keep and skip is one `RefineStep` with the cumulative counters at that
moment.

`python -m reprel.scripts.refine --config CFG --operator NAME --start empty|all|PATH
[--policy never|always|dominated] [--prune-orders 3]` writes `refine.json` and
`<operator>.kept.yaml`. `PATH` is a DBN file; its `kept()` is the starting set.

- [ ] Tests: `counters` in the last step equals the result's `counters`; the three start
  options; an unknown operator is an error naming the valid ones.
- [ ] Commit: `feat(scripts): refine`.

**Done when:** the command on a toy config from each start writes a `kept.yaml` equal to the
planted minimal set.

### A6: caveats and edge conditions

- **The loop is only as good as the verifier.** A violation the sampler misses means a node is
  not added, or a needed node is pruned. The pruning-evidence rule (A6b) and the pass criterion
  (A5) limit this; they do not remove it. The experiment runs five verifier seeds for this
  reason and reports whether the final sets agree.
- **Minimal means no single node can be removed**, not the smallest possible set. Different
  orders can end at different sets; that is what `final_by_order` exposes.
- **Different sets can be the same abstraction.** Two nodes that always change together are
  interchangeable; the partition comparison detects this.
- **Termination.** Each add step adds at least one of finitely many nodes, so the add phase
  ends within the number of nodes; `max_iters` is a guard for a bug, not a tuning knob. A
  counterexample whose attribution names no node is recorded as residual and not acted on, so
  it cannot stall the loop.
- **Over-adding.** A joint counterexample adds all its nodes although fewer might do. Pruning
  removes the surplus.
- **Starting from everything.** Nothing is hidden, so the first verification is vacuous and the
  add phase does nothing; the work is all pruning. This is the most expensive start, one
  verifier call per node per order.
- **Starting from an LLM's DBN.** Only its kept set is used. A wrong edge that does not change
  the kept set is invisible to the loop.
- **The output is a set of nodes, not edges.** The loop does not produce or correct a DBN's
  edges. What goes back to the LLM is the residual and the step record (A8).
- **Exceptions and the residual.** Under `never`, violations in the exception set are skipped
  and reported; the final set is then not model-irrelevant, and the residual says where. Under
  `always` they are acted on like any other. `dominated` needs the exact solver of A7.
- **Problem size.** Nodes with no groundings at the verified size (other-object nodes with one
  object) are pruned as untestable there. A set found at one size is not guaranteed at a
  larger one; verification should be run at a size where every node has groundings.
- **Cost.** About one verifier call per add step and one per node per pruning order. All of it
  is counted and reported.

## A7: exception sets and the optional exact solver

**Purpose.** Two things. First, sort violations into two kinds: an ordinary missing variable,
and a step that affects an object the operator is not about (an *exception*, such as `pickup`
boarding another passenger). Second, decide what to do with exceptions: ignore them, fix them,
or fix only those that could change the best action. The last needs the true values of the
subtask, which a small domain allows us to compute exactly.

### A7 explained with a worked example

Read this first; the sub-steps below only implement it.

**The setting.** Taxi, operator `pickup(p2)`. The key is the hand-written one: the taxi's cell,
where passenger 2 is, whether passenger 2 is aboard. Failure termination is on, the terminal
reward is 11, a step costs 0.1, an illegal action costs 1, the environment pays 10 for any
boarding, and the discount is 0.99.

**Two kinds of violation.** The verifier always reports the same thing: two states with one
key that behave differently. A7 asks *why* they behave differently.

*Kind 1, an ordinary missing variable.* Suppose the key left out where passenger 2 is.

| | State 1 | State 2 |
|---|---|---|
| taxi | depot A | depot A |
| passenger 2 | waiting at A | waiting at B |
| `pickup` | passenger 2 boards, subtask done | nothing happens, -1 |

The step changed facts about passenger 2, the operator's own object. Nothing happened to any
other passenger on either side. This is ordinary: the key is missing something about its own
object, and the fix is to add it.

*Kind 2, an exception.* The key is complete for passenger 2, but:

| | State 1 | State 2 |
|---|---|---|
| taxi | depot A | depot A |
| passenger 2 | waiting at B | waiting at B |
| passenger 1 | waiting at A | waiting at C |
| `pickup` | passenger 1 boards, subtask fails | nothing happens, -1 |

On the left the step changed facts about passenger 1, an object `pickup(p2)` is not about. On
the right it changed nothing about passenger 1. The two sides differ in what they did to
*another* object. That is the definition of an exception.

*Not an exception.* In Office World the last step of `deliver(X)` always marks the office as
visited, in both states of any pair. Both sides did the same thing to the other object, so
that alone is not an exception. This is why the rule compares the two sides and does not just
ask "was another object touched".

**Why the distinction matters.** An ordinary violation has a cheap fix: one more fact about
the operator's own object. An exception can only be fixed by putting facts about *other*
objects in the key, which makes the key larger and is exactly what a lifted, shared Q-table
tries to avoid. So for exceptions there is a real choice.

**The three choices, on the Kind 2 example.**

| Policy | What happens | Result |
|---|---|---|
| `never` | the violation is left alone and written to the residual list | the key stays as hand-written; the report says "not model-irrelevant, here is where" |
| `always` | it is fixed like any other | where the other passengers wait enters the key; the key is larger and model-irrelevant |
| `dominated` | it is fixed only if it could change which action is best | see below |

**What `dominated` checks, with numbers.** The question is: in these two states, would a
sensible agent ever press `pickup`? If not, it does not matter that the outcome of `pickup` is
unpredictable there, because the agent will not choose it.

Say passenger 2 is 10 steps away. The best plan is to drive there and board:

- ten moves at -0.1 each, discounted: about -0.96
- then boarding passenger 2: 10 from the environment plus the terminal 11, discounted by
  0.99^10: about +18.99
- value of the best action: about **18.0**

Pressing `pickup` at depot A instead:

- in State 1: passenger 1 boards, +10, the subtask fails, -11. Total **-1**, and it is over.
- in State 2: -1, then carry on from the same place: -1 + 0.99 x 18.0, about **16.9**.

Both are below 18.0. So `pickup` at A is a worse action in both states, by a clear margin. The
violation is *dominated*: real, but unable to change the agent's choice. Under `dominated` it
is left alone and listed, together with the margin.

**When `dominated` would say "fix it".** The same arithmetic with other numbers can come out
the other way.

- If the failure reward were -1 instead of -11, boarding passenger 1 would pay 10 - 1 = +9 and
  end the subtask. If passenger 2 is far enough away that the honest route is worth less than
  9, boarding the wrong passenger is the best action.
- Even with -11: if passenger 2 were more than about 125 steps away, the honest route would be worth
  less than -1, and failing on purpose would be better. The layouts here are far smaller than
  that, but nobody should take it on trust.

This is why the check is computed and not argued: whether exceptions are harmless depends on
the reward settings and the size of the map.

**How the values are obtained: the exact solver.** For a small problem, list every state the
subtask can be in, and compute the true value of every action in every state by value
iteration. No learning and no sampling, so the numbers above are exact, not estimates. This is
only possible when the states can be listed, which is why `dominated` is available only on
small problems and is an error elsewhere.

**What the solver's report says** (one row per reward setting):

| Field | Meaning |
|---|---|
| exception pairs | how many (state, action) combinations affect another object |
| of those, optimal | how many are a best action somewhere; zero means exceptions never change the choice |
| smallest margin | by how little the wrong-object action loses, at its closest |
| unachievable states | states where the subtask cannot be completed without such a step |
| policy optimal | whether acting greedily on the abstraction is optimal wherever the subtask is achievable |
| averaged-value error | how far the value per key is from the true values of the states sharing it |

"Of those, optimal = 0" together with "policy optimal = yes" is the precise form of the claim
"the hand-written abstraction is not model-irrelevant, but it preserves the right action".

**How this connects to the two loops.** In the baseline (A6), "fix" means add the variable. In
the LLM method (A9), "fix" means show the counterexample to the LLM. Under `never`, exceptions
are shown to nobody and simply reported.

**Produces (whole step):**

```python
def other_effects(op: OperatorInstance, state: State, next_state: State
                  ) -> tuple[frozenset[Atom], frozenset[Atom]]     # added, removed
def touches_other(op: OperatorInstance, state: State, next_state: State) -> bool

@dataclass(frozen=True)
class ExceptionPolicy:
    mode: str = "never"                         # "never" | "always" | "dominated"
    dominated: Callable[[Counterexample], bool] | None = None
    def acts_on(self, cx: Counterexample) -> bool

@dataclass(frozen=True)
class GroundSolution:
    states: tuple[State, ...]
    actions: tuple[Action, ...]
    q: np.ndarray
    def index(self, state: State) -> int
    def v(self) -> np.ndarray

def solve_subtask(domain: Domain, op: OperatorInstance, starts: Iterable[State],
                  semantics: SubtaskSemantics, gamma: float, counters: Counters,
                  tol: float = 1e-9, max_states: int = 2_000_000) -> GroundSolution

@dataclass(frozen=True)
class DominanceReport:
    states: int; cells: int; violating_cells: int
    exception_pairs: int                # (state, action) with touches_other
    exception_pairs_optimal: int        # of those, Q*(s,a) >= V*(s) - 1e-6
    min_gap: float                      # over members of violating cells, V*(s) - Q*(s,a)
    unachievable_states: int            # termination needs a touches_other step
    aggregated_max_error: float         # max |Q_agg - Q*| over non-violating cells
    policy_optimal_on_achievable: bool

def dominance_report(domain, op, abstraction, solution, semantics, gamma) -> DominanceReport
def dominated_by(solution: GroundSolution) -> Callable[[Counterexample], bool]
```

### A7a: effects on other objects and the classification

**Files:** create `reprel/verification/exceptions.py`; modify `verifier.py`; test
`tests/test_exceptions.py`.

`other_effects` returns the atoms added and removed by a step that mention an object whose type
is the type of one of the operator's roles and which is not one of its arguments.
`touches_other` is true when either set is non-empty.

A counterexample is in the exception set when the two sides of its minimal pair have different
`other_effects`. It is deliberately the difference that counts: a step that touches another
object in the same way on both sides is not an exception (review focus 8; in Office World the
last step of `deliver(X)` always sets `with(office)`). The verifier fills
`Counterexample.in_exception_set` and `OperatorReport.exception_violations`.

- [ ] Tests on `Grabber`: a pair whose sides affect different other objects is in the exception
  set; a pair whose sides affect the same other object identically is not; a pair differing
  only in the role object's own facts is not; classification uses the minimal pair.
- [ ] Commit: `feat(verification): exception classification`.

**Done when:** every `Grabber` counterexample is classified as planted.

### A7b: the three policies, wired into both loops

**Files:** modify `reprel/verification/exceptions.py`, `refine.py`, `llm_refine.py`; tests
`tests/test_exceptions.py`, `tests/test_refine.py`, `tests/test_llm_refine.py`.

| Policy | An exception-set violation is |
|---|---|
| `never` | left alone and listed as residual |
| `always` | treated like any other violation |
| `dominated` | left alone only if the action is strictly worse than the best action on both sides of the pair; otherwise treated like any other |

In A6 "treated" means its nodes are added; in A9 it means it is shown to the LLM. `dominated`
needs a `GroundSolution` and is an error at start-up without one.

- [ ] Tests: `never` on `Grabber` ends with a non-empty residual and no other-object node kept,
  in A6 and in A9; `always` ends `sound` with an other-object node kept; `dominated` without a
  solution raises.
- [ ] Commit: `feat(verification): exception policies`.

**Done when:** the same `Grabber` start gives the three planted outcomes under the three
policies.

### A7c: exact subtask solver

**Files:** create `reprel/verification/ground.py`; test `tests/test_ground.py`.

`solve_subtask` explores breadth-first from `starts` through `subtask_step`, treats
`outcome.terminal` as absorbing, and runs value iteration to `tol`. Starts are the enumerated
states in which `op.precondition_holds`. It exists only where the adapter is an
`EnumerableAdapter`. It refuses a stochastic domain, and stops with an error naming the count
if more than `max_states` states are reached.

- [ ] Tests: values on `Switches` equal hand-computed ones; `Noisy` raises (review focus 5);
  exceeding `max_states` raises; simulator steps are counted.
- [ ] Commit: `feat(verification): exact subtask solver`.

**Done when:** the hand-computed values match to `1e-9`.

### A7d: dominance report, the `dominated` policy, and the command

**Files:** modify `reprel/verification/ground.py`; create `reprel/scripts/ground_check.py`;
test `tests/test_ground.py`.

`dominance_report` compares the abstraction with the exact solution: how many state-action
pairs touch another object, how many of those are optimal, the smallest margin by which they
lose, whether the greedy policy on the abstraction is optimal wherever the subtask can be
completed without such a step, and the error of values averaged over each key (uniform
weights). `dominated_by` turns a solution into the test the `dominated` policy uses.
`ground_check` prints one row per combination of `subtask_reward` and
`fail_on_precondition_break`.

- [ ] Tests: with no ungrounded action, `exception_pairs == 0` and
  `aggregated_max_error < 1e-6`; on `Grabber`, a planted case where the wrong-object action is
  optimal gives `exception_pairs_optimal > 0` and `dominated` refines on it; a planted case
  where it never is gives 0 and `dominated` leaves it as residual.
- [ ] Commit: `feat(verification): dominance report and dominated policy`,
  `feat(scripts): ground_check`.

**Done when:** both planted `Grabber` cases give the expected row.

### A7: caveats and edge conditions

- **An exception is a label, not a verdict.** It says the violation comes from a step that
  affects another object differently on the two sides. It does not say the violation is
  harmless; only the `dominated` test addresses that.
- **Which objects count as "other".** Only objects of the same type as one of the operator's
  roles. An effect on an object of an unrelated type is an ordinary violation, not an
  exception.
- **The classification depends on the minimal pair.** If attribution could not reduce a pair
  (A5), the classification is made on the unreduced pair and marked as such.
- **`dominated` needs every state listed.** It is available only for small problems. For Taxi
  that means a small layout and two or three passengers; the state count is checked against
  `max_states` before any work.
- **Optimal for the subtask is not optimal for the task.** The solver values one operator in
  isolation: completing or failing the subtask ends the calculation. It does not see what the
  planner does afterwards. "The right action is preserved" therefore means right for the
  subtask as defined by its reward and termination, which is what RePReL's learners optimise.
- **The answer depends on the reward settings.** Whether a wrong-object action is ever optimal
  changes with the terminal reward, the failure reward, the step cost and the discount. The
  report is printed for each combination of settings for that reason, and a conclusion drawn
  under one setting does not transfer to another.
- **Ties.** An action within `1e-6` of the best counts as optimal, so a wrong-object action
  that ties with the best is refined on.
- **States where the subtask cannot be completed** without a wrong-object step are counted
  separately (`unachievable_states`) and left out of the policy check.
- **The averaged-value error uses uniform weights** over the states of a key. A learner weights
  them by how often it visits each, so its error may differ.
- **With failure termination on**, the wrong-object step also ends the subtask. It is still
  classified as an exception; the policy decides what happens next.

## A8: prompt and feedback text

**Files:** create `reprel/verification/feedback.py`; modify `reprel/scripts/refine.py`; test
`tests/test_feedback.py`.

**Produces:**

```python
def render_prompt(nodes: NodeSet, rules: str, operator_text: str) -> str
def render_feedback(result: RefineResult, nodes: NodeSet,
                    describe: Callable[[State], str]) -> str
```

`render_prompt` produces the layout of `Generate/prompts/initial_prompt.txt` (Setup, Domain,
Predicates, Operator, Nodes, Task) from a node set, using labels, with static nodes listed
under "never changes". The Domain rules and the operator's description are text supplied per
domain; nothing in them is generated. `render_feedback` lists, in the prompt's vocabulary: the
edges whose absence caused each `add` step, with its counterexample as text; the nodes pruned;
and the residual. `refine` writes it as `feedback.txt`.

- [ ] Tests: golden text for `Grabber` for both functions; every node label in the feedback is
  one that `load_dbn` accepts.
- [ ] Commit: `feat(verification): prompt and feedback rendering`.

**Purpose, in plain words.** Everything the LLM reads is produced here. Three texts:

| Text | Function | When it is used |
|---|---|---|
| first prompt | `render_prompt` | once per operator, to get the first DBN |
| round prompt | `render_round_prompt` (specified in A9a, lives in this file) | each round of the LLM method: current edges plus counterexamples |
| baseline summary | `render_feedback` | after a baseline run (A6): what was added, pruned, left unfixed |

The first prompt has a generated part (the node list, from A2) and a hand-written part (the
domain's rules and the operator's description, supplied by the domain adapter). The same
function produces the prompt for every domain, so prompts differ only in content, not layout.

**A8: caveats and edge conditions**

- **The hand-written rules text is the LLM's only description of the dynamics.** If it is
  wrong or incomplete, the DBN will be too. The existing Taxi prompt is an example: it
  describes drop-anywhere and other rewards than the repository's (B1 corrects it).
- **The rules text must not leak the answer.** A sentence such as "the reward depends only on
  the taxi and the passenger" tells the LLM the abstraction. The rules describe what actions
  do; they do not say what matters.
- **Names.** The prompt and the loader must use the same node names. Open: print the code's
  canonical names and drop the label map (walkthrough log, A3).
- **No per-predicate definitions** are printed unless the optional description map is adopted
  (walkthrough log, A2); the LLM infers meaning from names and rules.
- **Layout is frozen by golden tests.** Any change to the wording changes the LLM's input and
  so the results; prompts are versioned, and each stored transcript records the prompt it
  answered.
- **Static nodes are listed but marked as never changing**, so the LLM can use them as parents
  (walls affect movement) without proposing edges into them.

## A9: LLM-driven refinement (the method)

Added 2026-11-30. This is the method under study. The automatic add-and-prune loop of A6 is
its baseline.

**Purpose.** The LLM writes the DBN, the verifier tests it, and the counterexamples go back to
the LLM in the prompt. The LLM revises the edges. Repeat until the verifier passes or a round
limit is reached. Unlike A6, the output is a DBN with edges, not only a set of nodes, and the
revision is made by reasoning about the domain, not by a fixed rule.

**One round.**

1. Load the current DBN (A3a) and take its kept set (A3b).
2. Verify it (A5). Re-test every counterexample from earlier rounds first; these are cheap,
   since each is one stored pair and one action.
3. If it passes, stop.
4. Render the feedback prompt (A8): the original prompt, the current edges, and up to
   `max_examples` counterexamples as text.
5. Send it to the LLM and parse the answer with the same parser as the first response. A
   malformed answer, or one the loader rejects, is sent back once with the loader's error
   message; a second failure ends the run as `parse_failure`.
6. Record the round.

**How the round prompt is produced (decided 2026-11-30).** By a script, never by an LLM.
`render_round_prompt` is a fixed template filled in by code from the verifier's stored data;
the same inputs always give the same text, character for character. Each round sends one
fresh, self-contained message (the LLM keeps no memory between rounds), assembled by joining
four blocks in this order:

1. the first prompt, unchanged;
2. `CURRENT EDGES`: every edge accumulated so far, one per line, in the answer format;
3. `COUNTEREXAMPLES`: up to `max_examples` blocks, as below;
4. a fixed instruction: the pairs have the same kept facts and different outcomes; add the
   edges needed to separate them; do not remove edges; answer in the same format.

**What a counterexample block contains.** The state is written as its ground atoms, taken
directly from the state object, not as prose. Static atoms (walls) are left out. Atoms are
sorted, and split into those the current DBN keeps and those it hides. The outcome is the
reward, whether the subtask terminated (and whether as success or failure), and the kept atoms
of the next state when the subtask did not terminate.

```
COUNTEREXAMPLE 1
operator: pickup(p2)
action: pickup
state A
  kept:   at(taxi,l_3_4) at(p2,l_0_0)
  hidden: at(p1,l_3_4) dest(p1,l_7_7) dest(p2,l_7_0)
state B
  kept:   at(taxi,l_3_4) at(p2,l_0_0)
  hidden: at(p1,l_7_7) dest(p1,l_3_4) dest(p2,l_7_0)
outcome A: reward -1.0, terminated: yes (failure)
outcome B: reward -1.0, terminated: no, next kept: at(taxi,l_3_4) at(p2,l_0_0)
```

The adapter's `describe` is not used in prompts; it remains only for reports read by people.
How much more than this the block says is the setting `hint`:

| `hint` | Added to the block |
|---|---|
| `none` | nothing: the two states and the two outcomes as above |
| `diff` | a line `differs: at(p1,l_3_4) | at(p1,l_7_7) ...` listing the atoms that differ |
| `node` | also a line `responsible node: at(Q,L)` from attribution |

`node` is close to dictating the answer; `none` asks the LLM to find the cause itself. All
three are run and compared.

**Stopping rule (decided 2026-11-30).** Rounds of feedback and update repeat until the
verifier passes or `max_rounds` rounds have been done, whichever comes first. A run also stops
early on `no_change` (the response adds no edge) and on `parse_failure`.

**Edges are only added (decided 2026-11-30).** For now the LLM cannot remove edges. The DBN
after a round is the union of the previous edges and the edges in the response; an edge the
response leaves out is kept, and the number of such omissions is recorded per round. The prompt
says so, and shows no evidence for removal. Consequences: the kept set can only grow, so the
key only gets finer and a counterexample resolved in one round stays resolved; the final DBN
may keep nodes it does not need, and the comparison with A6 (which prunes) reports the size
difference. Letting the LLM remove edges, with the pruning test of A6b as its evidence, is a
recorded extension.

**Produces:**

```python
class Reviser(Protocol):
    def revise(self, prompt: str) -> str: ...        # prompt text in, raw response text out

@dataclass(frozen=True)
class EndpointConfig:
    base_url: str                       # e.g. http://localhost:11434/v1 for a local server
    model: str
    api_key_env: str | None = None      # name of the environment variable holding the key
    temperature: float = 0.0
    max_tokens: int = 2000
    timeout_s: float = 120.0
    retries: int = 2

class EndpointReviser:                                # hosted endpoint or local LLM
    def __init__(self, cfg: EndpointConfig) -> None
class FileReviser:                                    # manual fallback, no network
    def __init__(self, directory: Path) -> None
class RecordedReviser:                                # replays stored responses, for tests
    def __init__(self, responses: Sequence[str]) -> None

@dataclass(frozen=True)
class LLMRound:
    index: int
    dbn: DBN
    kept: frozenset[str]
    report: OperatorReport
    shown: tuple[Counterexample, ...]                 # what was put in the prompt
    reopened: tuple[Counterexample, ...]              # must be empty while edges are add-only
    edges_added: int; edges_omitted: int              # omitted: left out by the response, kept
    prompt: str; response: str
    counters: Counters

@dataclass(frozen=True)
class LLMRefineResult:
    operator: str
    rounds: tuple[LLMRound, ...]
    status: str            # "passed" | "round_limit" | "parse_failure" | "no_change"
    final: DBN
    residual: tuple[Counterexample, ...]
    llm_calls: int; prompt_chars: int; response_chars: int
    counters: Counters

def render_round_prompt(base_prompt: str, dbn: DBN, shown: Sequence[Counterexample], *,
                        hint: str) -> str             # in feedback.py (A8); pure template

def llm_refine(verifier: Verifier, spec: OperatorSpec, initial: DBN, reviser: Reviser, *,
               base_prompt: str, hint: str = "diff", max_rounds: int = 10,
               max_examples: int = 3,
               policy: ExceptionPolicy = ExceptionPolicy("never")) -> LLMRefineResult
```

**The LLM is a function call (decided 2026-11-30)**, to a hosted endpoint or to a local LLM.
`EndpointReviser` covers both with one implementation: it posts the prompt to
`<base_url>/chat/completions` in the OpenAI-compatible chat format, which local servers
(Ollama, vLLM, llama.cpp) and many hosted endpoints accept, and returns the text of the reply.
It uses the standard library's `urllib`, so there is no new dependency. The API key, when one
is needed, is read from the environment variable named in the config and is never written to a
config file, a log or a transcript. Timeouts and HTTP 429 or 5xx responses are retried
`retries` times with a pause; after that the run stops with the error and can be resumed from
the same round. Every prompt, response, model name and setting is stored in the round's folder.
A backend with a different wire format is added as another class behind `Reviser`.

`FileReviser` remains as a fallback without network: it writes `round_<k>/prompt.txt` and
returns the content of `round_<k>/response.txt`, stopping with a message when that file is
missing. `RecordedReviser` replays stored responses and is what the tests use.

### A9a: counterexample bank and round prompt

**Files:** modify `reprel/verification/feedback.py`; create `reprel/verification/bank.py`;
tests `tests/test_feedback.py`, `tests/test_bank.py`.

The bank stores every counterexample found, re-tests them against a new abstraction (two
`subtask_step` calls each), and selects which to show: unresolved ones first, one per
responsible node before a second for any node, at most `max_examples`.

- [ ] Tests: golden prompt text on `Grabber` for each `hint`; a resolved counterexample is not
  shown again; one that fails again is listed under `reopened`; selection prefers distinct
  responsible nodes.
- [ ] Commit: `feat(verification): counterexample bank and round prompt`.

**Done when:** the three golden prompts match and re-testing a stored pair costs two steps.

### A9b: revisers and response handling

**Files:** create `reprel/verification/reviser.py`; move the response parser of
`Generate/edges_to_dbn.py` into `reprel/abstraction/dbn.py` as `parse_edges(text, nodes) -> DBN`
and have the script call it; tests `tests/test_reviser.py`, `tests/test_dbn.py`.

- [ ] Tests: `EndpointReviser` against a stub HTTP server started in the test on localhost:
  the request carries the model, temperature and prompt; the reply text is returned; a 500 is
  retried and then succeeds; a timeout after the last retry raises; the key is taken from the
  named environment variable and does not appear in the stored round folder. No test contacts
  a real endpoint.
- [ ] Tests: `FileReviser` writes the prompt, stops when the response is missing, and resumes
  when it is present; `RecordedReviser` replays in order and raises when exhausted;
  `parse_edges` on the stored sample response gives the same DBN as today's script; a response
  naming an unknown node gives the loader's error.
- [ ] Commit: `feat(verification): revisers`, `refactor(abstraction): shared edge parser`.

**Done when:** a round runs end to end against the stub server, and by hand through
`FileReviser`.

### A9c: the loop

**Files:** create `reprel/verification/llm_refine.py`; test `tests/test_llm_refine.py`.

- [ ] Tests with `RecordedReviser` on `Switches`: a response that adds the right edge ends as
  `passed` in one round; a response identical to the current DBN ends as `no_change`; responses
  that never fix it end as `round_limit` with the residual filled; a malformed response is
  retried once with the error text and then ends as `parse_failure`; a response that fixes one
  counterexample and omits an earlier edge keeps that edge, counts the omission, and leaves
  `reopened` empty.
- [ ] Test: `llm_calls` and the character counts equal what the recorded reviser was given.
- [ ] Commit: `feat(verification): LLM-driven refinement loop`.

**Done when:** every status is reached by a scripted sequence of responses.

### A9d: the command

**Files:** create `reprel/scripts/llm_refine.py`; test `tests/test_llm_refine_script.py`.

`python -m reprel.scripts.llm_refine --config CFG --operator NAME [--dbn PATH] --rounds DIR
[--hint none|diff|node] [--max-rounds 10] [--max-examples 3]
[--reviser endpoint|file]`; the endpoint settings come from an `llm:` block in the config
(`base_url`, `model`, `api_key_env`, `temperature`, `max_tokens`). Without `--dbn`, round 0 sends the first prompt
to the LLM and uses its answer as the starting DBN writes one
folder per round (prompt, response, DBN, report) and `llm_refine.json`.

- [ ] Tests: resume after a missing response; output folder layout; exit codes as for `verify`.
- [ ] Commit: `feat(scripts): llm_refine`.

**Done when:** a full manual run on a toy domain leaves a complete round-by-round record.

### A9: caveats and edge conditions

- **Earlier fixes cannot be undone** while edges are add-only: the key only gets finer. The
  bank is still re-tested each round as a check, and a non-empty `reopened` is an error.
- **The result can be larger than necessary.** Nothing is removed, so an edge added on a wrong
  guess stays. The size of the final kept set against the baseline's pruned set is reported.
- **It may not converge.** The round limit ends the run with status `round_limit` and the
  residual. That is a result, and is reported, not retried.
- **It can only use nodes on the list.** A response naming anything else is rejected by the
  loader and sent back once.
- **A wrong first DBN cannot be corrected downwards.** If the starting DBN keeps a node that
  does not matter, it stays to the end.
- **Termination.** With add-only edges and a finite node list, the run ends within
  `max_rounds`, and a round that adds nothing ends it at once.
- **How much the prompt gives away.** With `hint=node` the LLM is nearly told the answer and
  the comparison with the baseline says little. `none` and `diff` are the informative settings.
- **Prompt length.** Each counterexample lists the non-static atoms of two states.
  `max_examples` bounds the number of blocks. For domains with many objects the hidden line
  can be long; if needed it is cut to the atoms of the nodes that differ, with a count of the
  rest.
- **No history of earlier rounds is shown** beyond the accumulated edges. Open: a short
  generated section listing the edges added in each earlier round.
- **Object names appear in the block** (`p1`, `p2`, `l_3_4`) while the DBN's nodes are lifted
  (`P`, `Q`, `L`). The `operator:` line gives the binding, so the LLM has to map `p2` to `P`
  and other passengers to `Q` itself; the first prompt explains this convention once.
- **Nondeterminism of the LLM.** The same prompt can give different answers. Every prompt and
  response is stored, runs are repeated, and the model name and settings are recorded. Results
  from a stored transcript are reproducible; a fresh query is not.
- **Contamination.** The LLM has very likely seen Taxi and the paper's table, so a correct
  first answer on Taxi is weak evidence. Office World is less exposed; the toy domains are
  unseen. Results are reported per domain for this reason.
- **Endpoint failures.** Network errors, rate limits and timeouts are retried and then stop
  the run; the run resumes from the failed round, so completed rounds are not paid for twice.
- **Local models and the response format.** A small local model may not follow the required
  EDGES layout. The parser's error is sent back once; repeated failure ends the run as
  `parse_failure`, which is reported per model as a result.
- **Cost and limits.** Hosted endpoints are billed per token. Prompt and response sizes are
  recorded per round, and `max_tokens` and `max_examples` bound each call.
- **Secrets.** The key lives only in an environment variable.
- **Endpoints that do not speak the OpenAI-compatible format** need their own reviser class.
- **Exceptions.** The policy applies as in A6: under `never`, exception-set counterexamples are
  not shown to the LLM and are reported as residual.
- **The verifier's blind spots carry over.** A pass means the verifier found nothing on
  sufficient evidence, exactly as in A5.

---

# Part B — domain adapters

## B0: bring Office World onto the branch

- [ ] Merge `origin/feature/m6-office` with `--no-ff`. Run the three checks and the A1 golden
  test. If the golden files no longer match, stop and report: that would mean the branch
  changes default Taxi outputs.

## B1: Taxi adapter

**Purpose.** Everything Taxi-specific that the core needs, in one place, and the checks that
the generic code reproduces what was hand-built for Taxi before. Nothing in Part A changes.

**What Taxi supplies** (the complete list of domain knowledge, also for the paper):

| Item | Content |
|---|---|
| static predicates | `wall` |
| legal state | the taxi on a free cell; each passenger exactly one of waiting at a depot that is not its destination, riding, or delivered at its destination; at most one riding; with `distinct_pickups` on, no two waiting passengers on one cell |
| value ranges | depots for a passenger's `at` and `dest`; free cells for the taxi's `at` |
| rules text | `Generate/prompts/taxi_rules.txt`: what each action does, the rewards, when the task ends |
| operator text | one paragraph each for `pickup(P)` and `drop(P)`: precondition, when it completes, when it fails |
| state listing | `enumerate_states`, for the exact solver on small configurations |

**Settings for the Taxi verification runs** (from the walkthrough): failure on precondition
break on; terminal reward 11, so failure reward -11; subtask reward = environment reward plus
terminal reward; `distinct_pickups` on. Tests that concern today's default behaviour say so.

### B1a: the adapter

**Files:** modify `reprel/domains/taxi.py` (`static_predicates = {"wall"}`); create
`reprel/domains/taxi_adapter.py`; test `tests/test_taxi_adapter.py`.

`TaxiAdapter`, registered with `@register_adapter("taxi")`: `is_valid`, `argument_values`,
`describe`, `enumerate_states`.

- [ ] Tests: every state reached in 2,000 random steps from 50 resets is valid; six hand-built
  illegal states are rejected (two riding; delivered and waiting; waiting at own destination;
  taxi in a wall cell; passenger with no condition; with `distinct_pickups`, two waiting on one
  cell); `enumerate_states` on the `five` layout with 2 passengers yields only valid states,
  no duplicates, and contains every state reached in the random steps.
- [ ] Commit: `feat(domains): Taxi adapter`.

**Done when:** the random-walk and hand-built cases agree with `is_valid`.

### B1b: the prompt, corrected and generated

**Files:** add `Generate/prompts/taxi_rules.txt`, `Generate/prompts/taxi_pickup.txt`,
`taxi_drop.txt` (operator text); regenerate `Generate/prompts/initial_prompt.txt` with
`render_prompt`; modify `Generate/edges_to_dbn.py` to use the shared parser; test
`tests/test_taxi_prompt.py`.

Corrections, so that the prompt describes `reprel/domains/taxi.py`:

| Existing prompt | Repository |
|---|---|
| 5x5 grid | `eight` layout by default |
| `drop` lets a passenger out anywhere | `dropoff` only works at the destination |
| step -1, useless `pickup`/`drop` -10 | step -0.1, illegal -1, pickup +10, delivery +20 |
| which waiting passenger boards is not stated | the lowest-numbered one at the cell |
| "Terminates when: is true in the current state." | condition missing |
| no wall node | `wall(L, Dir)` listed under "never changes" |
| failure not mentioned | the subtask fails, with the negative terminal reward, when another passenger boards |

- [ ] Tests: the generated prompt contains every node of N1 and no other node name; the rules
  text contains none of the phrases "depends only on", "is irrelevant", "does not matter".
- [ ] Commit: `fix(scripts): align the Taxi prompt with the implemented domain`.

**Done when:** the prompt is produced by `render_prompt` and reviewed by you once by eye.

### B1c: nodes and DBN, checked against what exists

- [ ] N1: for `pickup(P)` and `drop(P)`, the generated non-static state nodes are `at(taxi,L)`,
  `at(P,L)`, `in(P,taxi)`, `dest(P,L)`, `delivered(P)`, `at(Q,L)`, `in(Q,taxi)`, `dest(Q,L)`,
  `delivered(Q)`, plus `action`; Next is the nine state nodes plus `reward` and `terminated`.
  The only static node is `wall(L,Dir)`.
- [ ] N2: `tests/data/pickup_sample.json` (today's `Generate/dbn/pickup.json`) loads, and its
  closure is `{at(taxi,L), at(P,L)}` (in the old spelling, through the label map if it is
  kept, or after a one-off rename of the test file if it is dropped).
- [ ] N3, default semantics: `reprel_dbn` and `reprel_dfoci`, 20,000 steps, 2 passengers,
  seed 0, give the same `metrics.csv`.

**Done when:** N1 to N3 pass.

### B1d: the baseline loop on Taxi

R1 to R7 through `refine` with the default perturber, 2 passengers unless stated, with the
settings above:

| # | Test |
|---|---|
| R1 | policy `never`, start empty, `pickup`: the final partition equals `dfoci`'s; no other-passenger node is kept |
| R2 | policy `never`, start `pickup_sample.json`: no `add` step; the residual is non-empty and every counterexample in it is in the exception set; with 1 passenger the residual is empty |
| R3 | policy `never`, start with all nodes: every `Q` node is pruned; the final partition equals `dfoci`'s |
| R4 | policy `always`: the final set contains `at(Q,L)` and does not contain `in(Q,taxi)` or `dest(Q,L)`; the report is `sound`; the number of keys is larger than in R1 and the ratio is recorded |
| R5 | `pickup` without `at(P,L)`, no refinement: a violation outside the exception set attributed to `at(P,L)` |
| R6 | R1 and R3 for `drop`: final partition equals `dfoci`'s, residual empty |
| R7 | R1 with 3, 4 and 5 passengers gives the same final set as with 2 |
| R8 | R4 with failure termination off: the final set also contains `dest(Q,L)` or `in(Q,taxi)` (the subtask continues with the wrong passenger aboard) |

R4 and R8 are predictions from the walkthrough's argument. If either comes out differently it
is recorded under Findings, not adjusted.

- [ ] If any of R1 to R8 needs `TaxiAdapter.perturber`, write it, and record under Findings
  which test failed with the default and why.
- [ ] Commit: `test(verification): Taxi acceptance for the baseline loop`.

### B1e: the LLM method on Taxi

The first DBN is obtained by sending the first prompt through the reviser; `llm_refine` does
this itself when `--dbn` is not given. Tests use `RecordedReviser` with stored transcripts; the
real runs use the endpoint.

| # | Test |
|---|---|
| L1 | recorded transcript whose first answer equals the hand D-FOCI, policy `never`: status `passed`-with-residual in round 0, no LLM call after the first |
| L2 | recorded transcript whose first answer omits `at(P,L)`: the round prompt contains a counterexample block whose differing atoms are `at(p?,·)` of the role passenger; a recorded reply adding the edge ends the run as passed |
| L3 | policy `always`, recorded replies that add the edge from `at(Q,L)`: ends `sound`; the final kept set equals R4's or contains it |
| L4 | the round prompt for L2 equals a stored golden text |

- [ ] Real runs (endpoint): `pickup(P)` and `drop(P)`, three hint settings, policies `never`
  and `always`, 5 repeats each; transcripts stored under `results/llm_refine/taxi/`.
- [ ] Commit: `test(verification): Taxi acceptance for LLM refinement`,
  `results(taxi): LLM refinement transcripts`.

### B1: caveats and edge conditions

- **Contamination.** Taxi and the paper's D-FOCI table are very likely in the LLM's training
  data. A correct first answer here shows little. Taxi serves as the check that the machinery
  works; the evidence about the LLM comes from Office and the toy domains.
- **`is_valid` carries the setup assumption.** With `distinct_pickups` on, shared pickup cells
  are declared illegal, so the tie-break is never tested. With it off, the tie reappears as
  residual. Which setting a result was obtained under is stated beside it.
- **`distinct_pickups` needs at most as many passengers as depots** (four); R7's 5-passenger
  case therefore runs with it off and is expected to show the tie in the residual.
- **The exact solver's size.** `enumerate_states` is practical on the `five` layout with 2 or
  3 passengers; the `eight` layout with 3 may exceed `max_states`, which is reported, not
  worked around.
- **N3 uses default semantics** because it compares with existing runs; everything else uses
  the settings above. Mixing the two would make results incomparable.
- **The old sample response** was written for a different Taxi (drop anywhere). It is kept
  only as a loader test, not as a result.
- **Operator text states when the subtask fails.** That is a description of the dynamics and
  is allowed; it must not say which variables matter.

## B2: Office World adapter

**Purpose.** The test of the claim that the core is domain-independent. Office World is added
by writing an adapter and text files only. If any Part A file has to change to make it work,
that is a finding and is reported as one.

**Office World in brief** (read from `origin/feature/m6-office`). A grid with an agent and
items (`mail`, `coffee`, `office`, and lettered locations for the visiting tasks). The only
actions are the four moves. Entering a cell that holds an item sets `with(item)`; entering the
office with an item delivers it. Items never move. The environment pays +100 when the whole
task goal holds. Operators: `pickup(X)`, which completes when `with(X)`, and `deliver(X)`,
which completes when `delivered(X)` and also sets `with(office)`.

**How it differs from Taxi, and why each difference matters here.**

| Office World | Consequence |
|---|---|
| no action takes an object; every move can pick up whatever is on the cell | every action can affect an object the operator is not about, not just one special action |
| the operators' preconditions say nothing about other items | walking over another item does not break `pickup(X)`'s precondition, so failure termination never fires; the switch that handled wrong pickups in Taxi does nothing here |
| `at` never changes for items and changes for the agent | cannot be declared static per predicate; handled by the `fixed` report |
| `coffee` is on two cells | `at(X,L)` has two true atoms for one object |
| the +100 and the end of the episode depend on the whole goal | under the environment reward, the subtask's reward depends on other items |

**What Office supplies:**

| Item | Content |
|---|---|
| static predicates | `office`, `plant`, `wall` |
| legal state | the agent on a cell of the map; item `at` atoms exactly as in the layout; for `mail` and `coffee`, not both `with` and `delivered` |
| value ranges | all cells for the agent's `at`; an item's own cells for its `at` (so it cannot vary) |
| rules text, operator text | `Generate/prompts/office_rules.txt`, `office_pickup.txt`, `office_deliver.txt` |
| state listing | `enumerate_states`; Office is small enough for the exact solver |

**Settings.** Reported under both subtask rewards: environment reward plus terminal reward (the
default, comparable with baselines), and `intrinsic` with `step_cost: -1.0`. Failure on
precondition break is on for uniformity and is expected never to fire. Tasks: `deliver_both`
and `visit_abcd`.

### B2a: the adapter

**Files:** modify `reprel/domains/office.py`
(`static_predicates = {"office", "plant", "wall"}`); create `reprel/domains/office_adapter.py`;
test `tests/test_office_adapter.py`.

- [ ] Tests: every state reached in 2,000 random steps is valid; hand-built illegal states are
  rejected (an item moved off its layout cells; `with` and `delivered` both true for `mail`;
  agent off the map); `enumerate_states` yields only valid states, no duplicates, and contains
  every state reached in the random steps.
- [ ] Commit: `feat(domains): Office World adapter`.

### B2b: prompts

**Files:** add the three text files above; generate the prompts with `render_prompt`; test
`tests/test_office_prompt.py`.

- [ ] Tests: the generated prompt contains exactly the generated node names; the rules text
  passes the same "does not say what matters" phrase check as Taxi's.
- [ ] Commit: `feat(scripts): Office World prompts`.

### B2c: verifier and baseline loop

- [ ] O1: `git diff` of every Part A file between the end of B1 and the end of B2 is empty.
- [ ] O2: `verify` and `refine` run to the end for `pickup(X)` and `deliver(X)` on both tasks,
  from the three starts, under both reward settings.
- [ ] O3: `results/refine/office.md` reports, per operator, start and reward setting: the final
  kept set, the hand-written D-FOCI set for that operator, whether the two partitions are
  equal on the explored states, the residual, and coverage.
- [ ] O4: `ground_check` on both tasks: the dominance report per reward setting.
- [ ] Commit: `results(office): verification and baseline refinement`.

### B2d: the LLM method on Office

- [ ] Recorded-transcript tests as L2 and L4 of B1e, for `pickup(X)`.
- [ ] Real runs (endpoint): `pickup(X)` and `deliver(X)`, both tasks, three hint settings,
  policies `never` and `always`, 5 repeats each, starting from the first prompt; transcripts
  under `results/llm_refine/office/`.
- [ ] `results/llm_refine/office.md`: per run, status, rounds, LLM calls, verifier calls,
  final kept set, comparison with the baseline's final set and with the hand-written D-FOCI.
- [ ] Commit: `results(office): LLM refinement transcripts and report`.

### B2: what is expected

Reported whichever way they turn out; none is asserted by a test.

- `at(X,L)` is `fixed` (items do not move), so neither loop has evidence to keep it although
  the hand-written spec lists it. The partitions should still be equal.
- Walking over another item during `pickup(X)` changes `with(Q)`. Those violations are in the
  exception set. Unlike Taxi they are not cut off by failure termination, so under `always`
  `with(Q)` is expected to enter the key.
- Under the environment reward, the +100 and the end of the episode depend on other items'
  `with` or `delivered`. These differences are in the reward, not in an effect on another
  object, so they are ordinary violations and both loops are expected to add an other-item
  node that the hand-written spec does not have. Under `intrinsic` the reward part goes away
  and the end-of-episode part remains.
- If so, the hand-written Office abstraction is model-irrelevant only under the intrinsic
  reward, and the size of what must be added under the environment reward is the cost of
  using the baselines' reward. That would be a result about RePReL, reported as such.

### B2: caveats and edge conditions

- **This is the first domain the core was not shaped around.** Something in Part A may turn
  out to assume Taxi. O1 makes that visible; a failure of O1 is listed under Findings with the
  commit that changed Part A, and O1 is not edited to pass.
- **Failure termination does nothing here**, because no precondition mentions other items.
  Whether to give Office operators such preconditions (for example "not `with(Q)`" for
  `pickup(X)`) is a modelling choice about the domain, not about the method, and is left as
  written by the Office branch.
- **Items on several cells.** With `coffee` on two cells the key for `pickup(coffee)` holds two
  `at` atoms. Transplants replace both together; edits change one.
- **Nothing to vary for items.** Their positions are fixed by the layout, so "other item"
  position nodes are reported `fixed`. Only `with` and `delivered` of other items can vary.
- **Small state space.** Good for the exact solver, but it also means few distinct keys; the
  number of contrasted pairs per node may fall short of the pass threshold, which is then
  reported as `under_sampled` unless the exact check replaces sampling.
- **Contamination is lower than for Taxi but not zero.** Office World comes from the reward
  machines literature and is described in the RePReL paper.
- **The planner solves goals in alphabetical order.** As in Taxi, states unreachable under
  that order can be built by perturbation; if they cause spurious violations the remedy is the
  same (state the assumption in `is_valid`), and doing so is recorded.
- **`plant` cells** are static and listed as such; what entering one does is described in the
  rules text exactly as the domain implements it.

**Findings.** Any change that Part A needed in order to pass O2, and any R test that needed a
Taxi-specific perturber, is listed in `results/refine/README.md` with the commit that made it.
A non-empty list means O1 failed for a stated reason; it is not hidden by editing O1.

---

# Experiment — LLM-driven refinement against the automatic baseline

**Revised 2026-11-30.** Two comparisons, on the same operators, verifier settings and seeds.

1. *Method against baseline.* From the LLM's first DBN: A9 (LLM revises from counterexamples,
   for `hint` in `none`, `diff`, `node`) against A6 (automatic add and prune). Reported for
   both: whether it ended in a pass, verifier calls, simulator steps, the final kept set,
   whether its partition equals the hand-written D-FOCI's, and the residual. For A9 also:
   rounds, LLM calls, prompt and response size, counterexamples shown, and how many earlier
   ones were reopened.
2. *Does the LLM start help the baseline.* The table below, as first planned.

A9 runs call the LLM through the endpoint reviser, at temperature 0, with every transcript
stored. Each domain, operator and hint setting is run 5 times; the model and endpoint are a
decision (see the walkthrough log).

- [ ] `results/llm_refine/README.md` with the comparison table, the transcripts' location, and
  the model name and settings used.
- [ ] State plainly, per domain: whether A9 reached a pass, in how many rounds, and whether it
  cost fewer or more verifier calls than A6. If A6 does as well or better, say so.

## Baseline table: does the LLM start help

Both domains. Operators: Taxi `pickup`, `drop` with 2 and 3 passengers; Office `pickup`,
`deliver` on `deliver_both` and `visit_abcd`. Policy `never`, semantics at defaults, 5 verifier
seeds.

| Start | Initial kept set |
|---|---|
| LLM | closure of the DBN in `Generate/dbn/<domain>/<operator>.json` |
| empty | nothing |
| all | every non-static state node |

Reported per domain, operator and start, as mean, minimum and maximum over the seeds:

- verifier calls and simulator steps, split into exploration, testing and attribution;
- number of `add` and `prune` steps;
- the final kept set and whether it is the same across seeds and across pruning orders;
- the residual: count, and the nodes responsible;
- whether the final partition equals the hand-written D-FOCI's.

The LLM's own cost is one query per operator and is stated beside the table, not folded into
the counts. Exploration is shared by the three starts and is shown separately so the comparison
is on testing and attribution steps.

- [ ] `reprel/scripts/loop_experiment.py --config CFG --operators ... --starts llm empty all
  --seeds 0 1 2 3 4` writes one CSV row per run.
- [ ] `results/refine/README.md` with the table and the command.
- [ ] State the answer plainly: for each domain, whether the LLM start used fewer verifier
  calls and simulator steps than empty and than all, and by how much. A start that is not
  cheaper is reported as such.
- [ ] Commit: `feat(scripts): loop experiment`, `results: refinement cost by starting point`.

---

# Part C — case study: ungrounded actions in Taxi

Everything here is about Taxi and uses Parts A and B without changing them.

## C1: exact check of the reward condition (gate)

Revision 1's Task 3. The solver is A7's; this task runs it on Taxi.

**Files:** create `reprel/domains/taxi_case.py`; tests `tests/test_taxi_case.py`.

**Produces:** `exception_kind(op, state) -> str`, returning `"away"` when the taxi is not on the
operator passenger's cell and `"tie"` when it is, and a table builder that splits
`DominanceReport.exception_pairs` by kind.

- [ ] Run `ground_check` for `pickup(p1)` and `pickup(p2)`, `eight`, 2 passengers, gamma 0.99,
  tR 10, under the four semantics, with shared and with distinct pickup depots (C2).
- [ ] `results/taxi_ground/README.md` with the table and the command.
- [ ] Commit: `results(taxi): reward-condition check for pickup`.

**Stop here and report.** The table decides how the third claim of C4 is stated:

| Outcome | Consequence |
|---|---|
| no exception action is optimal under `intrinsic` + failure, some are under `env` | the claim holds as written, with Taxi as the counterexample for the environment reward |
| none is optimal under any combination | the claim holds for Taxi as it is; the reward option is an ablation |
| some are optimal under `intrinsic` + failure | a `failure_reward` sweep is tried; if that fails the claim is withdrawn |

## C2: distinct pickup depots

**Files:** modify `reprel/domains/taxi.py`, `reprel/domains/taxi_adapter.py`; test
`tests/test_taxi.py`.

**Produces:** `TaxiConfig.distinct_pickups: bool = False`.

With the option on, `reset` draws the pickup depots without replacement
(`rng.permutation(len(depots))[:num_passengers]`), then each destination from the other depots.
With it off, `reset` is the current code line for line. `TaxiDomain.__init__` raises
`ValueError` when the option is on and there are more passengers than depots. `step` is not
touched. `TaxiAdapter.is_valid` follows the option.

- [ ] Tests, option on, 1 to 4 passengers, 1,000 resets: no shared pickup depot; destination
  differs from pickup. Five passengers on `eight` raises, naming `5` and `4`.
- [ ] Test, option off: the first 20 reset states for seeds 0 to 4 equal those of `bdb71a6`
  (`tests/data/golden_resets.json`).
- [ ] Test: with the option on, no residual counterexample for `dfoci` is of kind `tie`; with
  shared depots at least one is.
- [ ] Commit: `feat(domains): optional distinct pickup depots in Taxi`.

## C3: learning runs

Settings as in `results/taxi/README.md`: `eight`, alpha 0.1, gamma 0.99, epsilon 0.75 to 0.01
over 2000 episodes, tR 10, evaluation every 20k steps with 20 episodes, 5 seeds, 1.5M steps,
`reprel_dfoci`. The baseline is the committed `results/taxi/` data.

| experiment | `subtask_reward` | `fail_on_precondition_break` | runs |
|---|---|---|---|
| `taxi_p2_fail` | env | true | 5 |
| `taxi_p2_intrinsic` | intrinsic | false | 5 |
| `taxi_p2_both` | intrinsic | true | 5 |
| `taxi_p3_both` | intrinsic | true | 5 |

- [ ] `scripts/run_taxi_semantics.sh` with the exact commands. Time one seed and report the
  estimated total before starting the rest.
- [ ] `results/taxi_semantics/README.md`: steps to 90% success, final success and return,
  subtask failures per episode, and post-convergence dips per seed (an evaluation with success
  below 0.9 after the first at or above 0.9, unless `results/taxi/README.md` defines it
  otherwise). State whether the dips change; a null result is reported as such.
- [ ] Commit: `results(taxi): learning curves under intrinsic reward and precondition failure`.

## C4: theory note

**File:** `docs/theory-ungrounded-actions.md`. Scope stated in its first paragraph: a case
study of one domain, with definitions general enough to restate elsewhere.

- [ ] Definitions: role-local abstraction, ungrounded action, exception set, model-irrelevant
  outside the exception set.
- [ ] **Impossibility.** With an ungrounded action that can reach the exception set, no
  role-local abstraction is model-irrelevant; any model-irrelevant one has at least
  `2^min(N-1, D-1)` classes per (taxi cell, P cell). Also what this does not show: the factor is
  at most 8 in Taxi.
- [ ] **Localisation.** With failure on precondition break, a role-local abstraction closed
  under the DBN is model-irrelevant outside the exception set.
- [ ] **Harmlessness**, split by `away` and `tie`, with the wording that C1's outcome allows.
  With distinct pickups there are no `tie` states and no assumption about the planner.
- [ ] **Convergence** of the A6 loop to the smallest node set that is model-irrelevant outside
  the exception set, with the case of jointly responsible nodes and why pruning order can
  matter.
- [ ] Each statement followed by the measured numbers (C1, B1, C3). Convergence of Q-learning
  under a changing behaviour policy is cited as an assumption, not proved.
- [ ] A related-work paragraph, written only after a literature check.
- [ ] Commit: `docs: ungrounded actions and the limits of role-local abstraction`.

---

## Order of work

A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, B0, B1, C1 (stop and report), B2, the experiment, C2, C3,
C4. C2 has to precede the distinct-depot rows of C1's table, so it is done just before C1 if you
want those rows in the first report. The manual model queries in B1 and B2 can happen at any
time before the experiment. Merged into `dynamic_abstraction` with `--no-ff` after review.

## Out of scope

- Box World. It arrives with B0 and nothing here is run on it. Known obstacles: its key uses
  sensor predicates, several slots are typed `object`, and its states are too many to
  enumerate.
- The closest-passenger planner option, and learning runs that use it or `distinct_pickups`.
- Targeted actions, or any change to a domain's `step`, actions or rewards.
- Anonymising other objects in keys. R4's ratio is measured with named objects and is an upper
  bound on the cost of a sound key.
- Calling an LLM from code. Prompts and responses are files under `Generate/`.
- Derived predicates and stochastic domains. A stochastic domain is detected and refused.
- A statistical test in place of exact comparison.
- Proving anything about Office World. Part C's statements are for Taxi.

### Recorded extensions (not planned, not scheduled)

- **Edge removal by the LLM** (2026-11-30). Show the LLM, each round, the kept nodes for which
  the verifier found no violation when hidden (the pruning test of A6b used as a probe), and
  let it drop edges. Needs the re-test of earlier counterexamples to guard against undoing
  fixes, and costs one verifier call per kept node per round.

- **Dead-end penalty when the planner finds no plan** (idea, 2026-11-30, unvalidated). After a
  failure the executor replans; that part is in A1. If replanning returns no plan, the idea is
  to keep running the current operator's learner and pay the negative terminal reward on every
  remaining step, marking the state as unrecoverable. Open questions before it could be
  planned: which operator's table receives those updates and under which key, whether a
  per-step penalty of that size swamps the values of ordinary states that share the key, and
  whether a single terminal penalty would do the same job. A1 keeps the executor's existing
  behaviour on a planning failure.

- **Where the verifier's states come from** (to search the literature, 2026-11-30). The plan
  perturbs states using domain knowledge supplied by the adapter (legal states, value ranges).
  The alternative needs no such knowledge: reach the informative states by exploration, either
  curiosity-driven (novelty of the hidden part given the key) or proposed by an LLM. To do:
  survey both lines and decide whether one can replace or complement the perturber. Either
  would rely on the statistical criterion of A5, since coverage is no longer by construction.
- **For the paper.** State the domain knowledge the method assumes, in one place: the predicate
  signature, the static predicates, and the adapter's `is_valid` and value ranges.

## Walkthrough log, 2026-11-30

Points settled or raised while going through the plan step by step. "Decided" items are already
written into the sections named. "Open" items wait for an answer.

**Framing**

- The low-level actions are primitive in every domain; only the planner's operators are lifted.
  The method must not assume an action belongs to the operator's object.
- Two properties are kept apart. *Model-irrelevant:* reward, termination and next key are
  predictable from the key for every action. *Optimal-policy-preserving:* the key keeps what is
  needed to choose the right action, even if the outcome of a bad action is not predictable.
  With failure termination, D-FOCI for Taxi `pickup(P)` plausibly has the second and not the
  first: pressing `pickup` away from P ends the subtask in one state and not in another with
  the same key, but is a bad action in both.
- Residual that termination does not remove: P and a lower-index passenger on one cell, where
  the correct action succeeds or fails under one key. Removed by `distinct_pickups` (C2) or by
  planner ordering.
- Open: which property is the headline, and so which exception policy the main table uses
  (`never`, `always`, `dominated`). Candidate: `dominated`.

**A0**

- Open: the domain-free test cannot search for bare predicate names (`at`, `in`, `with` occur in
  any Python file). Proposed: ban the imports and search string literals for atom-shaped text.
- Open: a fourth toy domain whose reward depends on objects outside the operator.

**A1**

- Decided: on a wrong pickup the subtask terminates as failed and the planner replans.
- Decided: the subtask reward keeps today's form, environment reward plus terminal reward, for
  comparability with the flat and hierarchical baselines. Terminal reward is positive on
  completion and its negative on failure. Taxi runs with the option on use 11 (20 accepted).
- Decided: the `intrinsic` reward mode stays in the core, off by default.
- Extension recorded: per-step penalty when the planner finds no plan.

**A2**

- Confirmed: nodes are lifted, one list per lifted operator, built from the operator's
  parameters and the predicate signature only; no DBN or D-FOCI input; a library function, not
  a script. States are sets of ground atoms throughout; there is no vector form.
- Confirmed: an other node `in(Q,taxi)` stands for the set of true atoms `in(q,taxi)` with q
  not the operator's object. The P/Q distinction is structural, not by variable name.
- Open: resolve `object` slots from observed states (current) or by declaration.
- Open: optional one-line description per predicate, printed in the prompt.
- Open: a guard in A5 that fails if a predicate declared static is seen to change.

**A3**

- Decided: split into A3a to A3d, each with tests, a commit and a "done when" line.
- Open: form of an other node in the key. Names kept (current, key grows with the number of
  objects), or names erased (existential reading, bounded, cannot express an index tie-break).
  Proposed: a setting, both reported. Handcrafted summaries such as "nearest other passenger"
  stay out of scope.
- Open: drop the label map and use the code's canonical node names in the prompt, so the LLM
  answers in the same names. The existing sample response would then need regenerating, which
  the corrected Taxi prompt requires anyway.

**A4**

- Confirmed: perturbation with adapter-supplied domain knowledge is the method of this plan;
  the knowledge assumed is to be stated in the paper.
- Extension recorded: exploration-driven state discovery (curiosity or LLM).
- Open: donor transplant as the primary proposal kind, edits second.

**A5**

- Decided: a pass is a statistical statement with a stated bound, per hidden node; see "A5
  addition". Caveats on determinism and stochastic domains are listed there.

**Taxi `pickup(P)`, as understood after the walkthrough (argument, to be confirmed by C1)**

- With failure termination and the precondition as scope: `in(Q,taxi)` and `dest(Q,L)` are not
  needed. `at(Q,L)` for waiting others is needed for model-irrelevance, because it decides
  whether a stray `pickup` ends the subtask; it is not needed for choosing the right action.
- "Nearest other passenger" in the key is model-irrelevant with 2 passengers and not with 3 or
  more: after a move, a passenger the key left out can become the nearest, so the next key is
  not determined.
- The set of cells with a waiting other passenger (names erased) is closed under the dynamics
  and bounded: at most 16 values with four depots, independent of the number of passengers.
- Decided: the same-cell tie is handled by domain setup, not by the abstraction and not by
  extra operator preconditions. The original paper and this repository use an index-ordered
  planner with lowest-index boarding; the multi-agent version uses distinct pickup depots.
- Consequence for the verifier: in play the tie cannot occur, but the perturber builds states
  directly and can recreate it (a lower-index passenger put back on P's cell, by edit or by
  transplant from an earlier stage of an episode). The domain setup therefore has to be stated
  in the Taxi adapter's `is_valid`. Default for the Taxi verification runs: `distinct_pickups`
  on, so `is_valid` rejects two waiting passengers on one cell. The index-ordered setup would
  need `is_valid` to know the active operator, which the adapter interface does not pass.
- Open (A5): the rollouts that collect base states use the planner with a uniformly random
  low-level agent, which rarely completes subtasks, so late-episode states are thin. Proposed:
  mix in a competent agent.

**A6 and A9 (2026-11-30)**

- Decided: the method is LLM-driven refinement, with counterexamples in the prompt (A9). The
  automatic add-and-prune loop (A6) is the baseline.
- Decided: the LLM is a function call to a hosted endpoint or a local LLM, through one
  OpenAI-compatible HTTP reviser built on the standard library; no new dependency. Manual
  file-based rounds remain as a fallback.
- Intended backends (2026-11-30): OpenAI's hosted API and a local Qwen model, among others.
  Both fit the planned reviser unchanged: OpenAI speaks the chat format natively
  (`base_url: https://api.openai.com/v1`, key from an environment variable), and a local Qwen
  served by Ollama or vLLM exposes the same format on localhost with no key. Comparing a
  hosted and a local model is then a config change. Still open: the exact model names for the
  reported runs.
- Decided: the round prompt is produced by a script from a fixed template, never by an LLM.
  States are printed as ground atoms, with the reward and termination of each side. One fresh
  message per round.
- Decided: 5 repeats per domain, operator and hint setting; all three hint settings are run.
  The endpoint and model stay open.
- Decided: rounds repeat until the verifier passes or n rounds are done. For now the LLM
  cannot remove edges; each round's DBN is the union of the previous edges and the response's.
  Removal by the LLM is a recorded extension.

## Decisions needed from you

1. **Exception sets are classified by a difference in `other_effects`, not by raw
   `touches_other`.** You asked for `touches_other`. Used raw, it would put every terminating
   step of Office's `deliver(X)` in the exception set, because that step always sets
   `with(office)`, and under `never` the loop would then stop refining on real violations
   there. The difference form agrees with raw `touches_other` on every Taxi case. Say if you
   want the raw form anyway.
2. **`object`-typed slots are resolved from the types observed in explored states.** The rule
   you gave covers typed slots. `at` is typed `(object, location)` in both domains, and without
   expansion the taxi's or agent's location would fall into an "other" node. The alternative is
   for the adapter to declare the types per slot.
3. **Static nodes exist as Now nodes, marked static, with no Next node.** So the generated Taxi
   set has `wall(L,Dir)`, which the hand-written table lacks. N1 therefore compares non-static
   nodes, and the prompt gains a "never changes" block. The alternative is to leave static
   nodes out of the node set altogether.
4. **A new class attribute `Domain.static_predicates`** in `reprel/core/domain.py`, default
   empty. It is the one change to the `Domain` interface.
5. **The default perturber's main move is transplanting from other explored states**, with
   single edits and collisions from `argument_values`. Rejection sampling from the ranges alone
   would rarely give a valid state in Taxi. An adapter may still override it.
6. **`render_prompt` is added to A8.** You asked for feedback text only. The experiment needs
   LLM DBNs for Office, and generating the prompt from the node set keeps both domains in one
   format. The rules text stays hand-written per domain.
7. **B0 merges `feature/m6-office` into this feature branch.** It was meant for `master` and
   also brings Box World and changes to `agents`, `execution/options.py` and
   `abstraction/none.py`. The alternative is to merge it into `master` first and rebase.
8. **Scope is the operator's precondition**, never the planner. Carried over from revision 1.
9. **`intrinsic` is step cost plus tR and nothing else**, so it also drops Taxi's illegal-move
   penalty and Office's plant penalty. Carried over.
10. **Feature branch name** `feature/abstraction-refinement` and **commit scope** `verification`.
11. **C1 is a gate** for C3 and C4 only. Parts A and B and the experiment do not wait on it.
12. **The experiment uses policy `never` and default semantics.** Adding `always`, or the
    `intrinsic` reward, multiplies the table; say if you want either as a second table.
