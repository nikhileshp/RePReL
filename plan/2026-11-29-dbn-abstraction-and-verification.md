# DBN abstraction and model-irrelevance verification — plan

Status: superseded on 2026-11-30 by `plan/2026-11-30-dfoci-convergence-and-verification.md`,
which keeps the environment unchanged. Kept for the probe result in section 0. No code was written.
Base branch: `dynamic_abstraction`. Feature branch after approval: `feature/dbn-verification`.

## 0. Scope of the condition (revised 2026-11-29 after review)

**Finding.** A throwaway probe (not committed) ran random actions inside planned subtasks
(`ExplorationCollector`, 60 episodes, seed 0) and then, for every visited state and primitive
action, compared subtask reward, termination and next key under the current `dfoci`
abstraction, grouped by `(operator, key, action)`.

| passengers | operator budget | pickup: cells with more than one outcome | drop |
|---|---|---|---|
| 1 | 50 and unlimited | 0 / 1320 | 0 / 1320 |
| 2 | 50 | 11 / 1320 | 0 / 1320 |
| 2 | unlimited (as in the M5 runs) | 23 / 1320 | 0 / 1320 |
| 3 | 50 | 13 / 1320 | 0 / 1320 |
| 3 | unlimited | 26 / 1320 | 0 / 1320 |

Cause: the primitive `pickup` takes no passenger. `TaxiDomain._pickup` refuses when anyone is
aboard and otherwise boards the lowest-index waiting passenger at the taxi's cell, so the
learner for `pickup(p1)` can board `p2`, and the key hides `p2`.

**The original is the same.** `taxi_domain/envs/relational_taxi.py` in
`harshakokel/RePReL-domains` (main branch, read from the fetched source, not run) has six
actions, with one `pick up` and one `drop`. Pickup is guarded by
`self.current_passenger is None` and boards `self.pickup.index(tuple(self.taxi))`, the first
passenger by index at the cell. So untargeted actions are the original behaviour, and targeted
actions are a change from it that the paper must state.

That check also turned up one difference in the existing rebuild, unrelated to this work: in
the original, `drop` while carrying at the wrong cell costs only the step cost, while
`TaxiDomain._dropoff` adds the illegal penalty of -1. See decision 14.

**Direction (decided).** Model irrelevance stays the condition, scoped as follows:

> The abstraction for operator `o` must be model-irrelevant on the states reachable from `o`'s
> precondition using only `o`'s own actions.

Two mechanisms make the hand-written Taxi abstraction satisfy it: the planner starts
`pickup(P)` only when the taxi is empty (already in `PICKUP.preconditions`), and inside an
operator only actions on that operator's objects are available (new, section 2a).

## 1. Files

| File | Change |
|---|---|
| `reprel/core/domain.py` | two optional class attributes (section 2) |
| `reprel/domains/taxi.py` | set those two attributes; `targeted_actions` option and targeted dynamics |
| `reprel/planning/operators.py` | `OperatorSpec.actions`, `OperatorInstance.actions`, `precondition_holds` |
| `reprel/domains/taxi_planning.py` | operator action sets; `make_taxi_planner(..., targeted=True)` |
| `reprel/agents/agent_pool.py` | agents are created with their operator's action count |
| `reprel/execution/` | executors index into the operator's action set (section 2a) |
| `reprel/planning/planner.py` | `operators` becomes part of the `Planner` interface |
| `reprel/abstraction/projection.py` | new: projection, lifting and pattern code moved out of `dfoci.py` |
| `reprel/abstraction/dfoci.py` | uses `projection.py`; behaviour unchanged |
| `reprel/abstraction/dbn_nodes.py` | new: `LiftedNode`, `LiftedNodes`, `lifted_nodes`, `render_nodes_for_prompt` |
| `reprel/abstraction/dbn.py` | new: `DBNSpec`, JSON loader, closure, `DBNAbstraction` |
| `reprel/abstraction/dbn_convert.py` | new: `dbn_from_dfoci` |
| `reprel/execution/subtask.py` | new: `SubtaskOutcome`, `subtask_step`; `RePReLExecutor` calls it |
| `reprel/verification/` | new package: `sources.py`, `perturb.py`, `condition.py`, `attribution.py`, `report.py`, `verifier.py` |
| `reprel/domains/taxi_verification.py` | new: `TaxiPerturber`, `TaxiStateSampler` |
| `reprel/config.py` | condition `reprel_dbn`, `VerificationConfig`, top key `verification` |
| `reprel/scripts/common.py`, `reprel/scripts/verify.py` | wiring and the new script |
| `reprel/configs/taxi_reprel_dbn.yaml`, `reprel/dbn/taxi.json` | config and the converted Taxi DBN |
| `scripts/run_taxi_m5.sh`, `results/taxi_targeted/` | driver and results of the M5 re-run (section 11) |
| `tests/test_dbn_nodes.py`, `test_dbn.py`, `test_subtask.py`, `test_verification.py`, `test_taxi_verification.py`, `test_verify_script.py` | one file per module |

The brief names `reprel/abstraction/dbn.py`. I split it into three files to stay inside the
200 to 400 line rule; `reprel.abstraction` exports everything, so imports do not change.

## 2. Changes to existing interfaces

1. **`Domain.static_predicates: ClassVar[frozenset[str]] = frozenset()`.** The domain does not
   currently say which predicates are static. Taxi sets `{"wall"}`.
2. **`Domain.predicate_variants: ClassVar[Mapping[str, tuple[tuple[str, ...], ...]]] = {}`.**
   `predicates` is typed, but Taxi declares `at: ("object", "location")`. With only that, the
   node builder cannot separate the taxi's location from a passenger's, and the hand-written
   statements could not be expressed. Taxi sets
   `{"at": (("taxi", "location"), ("passenger", "location"))}`. A predicate with an `object`
   slot and no entry is an error naming the predicate. `predicates` itself is untouched, so
   unification and all existing code behave as before.
3. **`Planner.operators`** (abstract property, `Mapping[str, OperatorSpec]`). Already present on
   `GTPyhopPlanner`; needed to validate a DBN file before training and to rebuild operator
   instances from a transitions file.
4. **`RePReLExecutor`** computes reward and termination through `subtask_step` instead of
   inline. Same arithmetic, same order of rng use.
5. **`dfoci.py`**: `_Pattern` and the body of `project` move to `projection.py`. `Pattern` gains
   one field, `distinct`, empty for D-FOCI.

6. **`OperatorSpec.actions: tuple[str, ...] = ()`**: the primitive actions available inside the
   operator, written with role variables. Empty means every domain action, so existing specs
   keep working. `OperatorInstance.actions` grounds them with the binding.
7. **`OperatorInstance.precondition_holds(state, *, signature=None) -> bool`**: the existing
   `preconditions` evaluated under the binding (a wrapper over `OperatorSpec.applicable`).
8. **`Domain.actions`** changes from a class attribute to an instance attribute, because the
   targeted Taxi has `4 + 2N` actions.
9. **`AgentPool`**: the factory takes the action count, and `get(name, n_actions)` passes it.
10. **`TaxiConfig.targeted_actions: bool = True`**. The default changes what every existing Taxi
    config means; the committed results in `results/taxi/` correspond to `false`, and that
    README gets a line saying so.

New domains must supply items 1 and 2, object-parameterised primitive actions, a precondition
and an action set per operator, and a `Perturber` (section 6).

## 2a. Targeted actions and operator action sets

- **Taxi actions.** With `targeted_actions: true`: `north south west east`, then `pickup(p1)
  dropoff(p1) ... pickup(pN) dropoff(pN)` in passenger order. `pickup(p)` boards `p` iff nobody
  is aboard, `p` is not delivered and `p` is at the taxi's cell. `dropoff(p)` delivers `p` iff
  `p` is aboard and the taxi is at `p`'s destination. Anything else is the illegal move, with
  the same rewards as today. With `false`, the current six actions and dynamics, unchanged.
- **Operator action sets.** `pickup(P)` and `drop(P)` both get
  `("north", "south", "west", "east", "pickup(P)", "dropoff(P)")`; with untargeted actions the
  last two are `"pickup", "dropoff"`. Only role variables may appear. A grounded action that is
  not in `domain.actions` is an error at config validation.
- **Executor.** The agent for an operator has `len(op.actions)` actions and its choice indexes
  `op.actions`. The table for `pickup` therefore has six columns for any number of passengers,
  which is what lets `agents.pkl` carry across transfer stages. `ExplorationCollector` and the
  verifier use the same sets.
- **Baselines.** `flat` has no operator, so it sees all `4 + 2N` actions; its table and its
  exploration grow with N, which changes the flat comparison and will be reported. `trl` and
  `hrl` options use all domain actions, and the `hrl` meta-controller's primitives become every
  grounded `pickup` and `dropoff`. `reprel_none` sees six actions per operator.
- **Tests.** Existing tests that assume the six untargeted actions are split: dynamics tests run
  for both settings, the rest pin whichever setting they are about.

## 3. Lifted nodes (A1)

```python
@dataclass(frozen=True)
class LiftedNode:
    id: str                       # "n3" or "c3"
    kind: str                     # "atom" | "action" | "reward" | "terminated"
    atom: Atom | None             # pattern; roles appear as their role name
    var_types: tuple[tuple[str, str], ...]   # free variable -> type
    other_vars: tuple[str, ...]   # variables that must differ from every role object
    static: bool
    slice: str                    # "now" | "next"

@dataclass(frozen=True)
class LiftedNodes:
    operator: str
    params: tuple[tuple[str, str], ...]
    now: tuple[LiftedNode, ...]
    next: tuple[LiftedNode, ...]
    def by_id(self, node_id: str) -> LiftedNode
    def next_of(self, now_id: str) -> str | None      # None for static and action

def lifted_nodes(domain: Domain, spec: OperatorSpec) -> LiftedNodes
```

Construction, in this fixed order: predicates in the declaration order of `domain.predicates`;
for each, its variants in declared order; for each argument slot, the choices are every operator
role whose type equals the slot type (in parameter order), then one "other" variable; slots
whose type matches no role get a single free variable. Nodes are the cross product over slots.
Free variables are named after their type (`Location`, `Dir`, `OtherPassenger`; numbered when a
type repeats within one atom) and are local to the node. `action` is the last "now" node;
`reward` and `terminated` are the last two "next" nodes. Static predicates have no "next" node.

Invariant, tested: under an injective binding, every ground atom of a valid state matches
exactly one "now" node.

Taxi, `pickup(P)` (`drop(P)` has the same list):

| now | pattern | next |
|---|---|---|
| n1 | `at(Taxi,Location)` | c1 |
| n2 | `at(P,Location)` | c2 |
| n3 | `at(OtherPassenger,Location)` | c3 |
| n4 | `in(P,Taxi)` | c4 |
| n5 | `in(OtherPassenger,Taxi)` | c5 |
| n6 | `dest(P,Location)` | c6 |
| n7 | `dest(OtherPassenger,Location)` | c7 |
| n8 | `delivered(P)` | c8 |
| n9 | `delivered(OtherPassenger)` | c9 |
| n10 | `wall(Location,Dir)` (static) | none |
| n11 | `action` | none |
| | `reward` | c10 |
| | `terminated` | c11 |

## 4. DBN spec, loaders, closure, abstraction (A2 to A4)

```python
@dataclass(frozen=True)
class DBNSpec:
    operator: str
    roles: tuple[str, ...]
    nodes: LiftedNodes
    edges: Mapping[str, frozenset[str]]        # child id -> parent ids
    def relevant_nodes(self, max_depth: int | None = None) -> tuple[LiftedNode, ...]

def dbn_from_json(data: Mapping[str, Sequence[str]], nodes: LiftedNodes) -> DBNSpec
def load_dbn_file(path: str | Path, domain: Domain,
                  operators: Mapping[str, OperatorSpec]) -> dict[str, DBNSpec]
def dbn_from_dfoci(spec: DFOCISpec, nodes: LiftedNodes,
                   object_types: Mapping[str, str]) -> DBNSpec
```

**JSON.** Per operator, `{"c1": ["n1", "n10", "n11"], ...}`. Errors, each naming the offending
id and listing the valid ones: an id that is not in `lifted_nodes`; a child id missing from the
object (an empty list is how "no parents" is written); a key that is a "now" id; a parent that
is a "next" id. On disk, one file holds all operators:
`{"domain": "taxi", "operators": {"pickup": {...}, "drop": {...}}}`.

**Converter.** Each D-FOCI literal maps to the set of nodes it covers: a role variable selects
the role-bound node; an existential variable in a role-typed slot covers both the role node and
the "other" node, because D-FOCI existentials can bind the role object; a predicate outside the
domain vocabulary (`move(Dir)`) maps to `action`. Each applicable statement adds, for every node
its target covers, the nodes its `influences` and `if` cover. `reward` gets the global and
per-operator reward parents, `terminated` the termination parents. A constant such as `taxi` is
resolved through `object_types` (taken from one reset state) and is accepted only if its type
has exactly one object; otherwise the converter raises, since a node cannot name a constant.

**Closure.** Seed with the parents of `reward` and `terminated`. Each round adds the parents of
`next_of(n)` for every relevant `n`. Stop at a fixpoint or after `max_depth` rounds. `action` is
followed but never returned.

**Abstraction.** `DBNAbstraction(path | specs, *, domain, max_depth=None,
other_objects="multiset")`, registered as `dbn`. Each kept node becomes a `Pattern`; matching
and lifting are the functions in `projection.py` that `dfoci` also uses, with the same
per-`(operator, roles)` cache. An "other" variable carries a `distinct` constraint so it never
matches a role object.

**Canonicalising other objects (my choice).** Objects matched by an "other" variable are
removed from the key by name. For each such object I collect the kept atoms that mention it,
replace its name with `_`, and call that frozenset its signature. The key is the frozenset of
role-lifted atoms plus one entry `("other", type, signature, count)` per distinct signature. It
is a multiset, so two passengers waiting at a cell differ from one. When no "other" node is
kept, the key is exactly the `dfoci` key. This is exact only when no kept atom mentions two
anonymised objects; a kept node with two "other" variables is rejected at construction.
`other_objects="names"` keeps real names (the `dfoci` behaviour) for comparison.

**Wiring.** `CONDITIONS` gains `reprel_dbn`; `build_runner` builds
`make_abstraction("dbn", domain=domain, **cfg.abstraction.params)` and validates the file against
`planner.operators` before training starts. `abstraction: {name: dbn, path: reprel/dbn/taxi.json}`.

## 5. Shared subtask step (B1)

```python
@dataclass(frozen=True)
class SubtaskOutcome:
    next_state: State
    env_reward: float
    reward: float            # env_reward + tR when terminated
    terminated: bool         # beta(o) holds in next_state
    done: bool               # environment done

def subtask_step(domain: Domain, op: OperatorInstance, state: State,
                 action: Action, rng: np.random.Generator) -> SubtaskOutcome
```

The verifier compares `reward`, `terminated` and `phi(next_state)`, and also
`terminated or done`, because that is the `terminal` flag the executor passes to
`agent.update` (decision 6).

## 6. Verification (B2 to B7)

```python
class StateSource(Protocol):
    name: str                                            # recorded on every base state
    def states(self, rng: np.random.Generator, n: int) -> Iterator[BaseState]

@dataclass(frozen=True)
class BaseState:
    state: State
    op: OperatorInstance
    source: str              # "explored" | "transitions" | "generated"

class Perturber(Protocol):
    def perturb(self, state: State, op: OperatorInstance, masked: Sequence[LiftedNode],
                kept: Sequence[LiftedNode], rng: np.random.Generator,
                n_random: int) -> Iterator[Perturbation]
    def apply_only(self, state: State, other: State, op: OperatorInstance,
                   nodes: Sequence[LiftedNode]) -> State | None
    def is_valid(self, state: State) -> bool

@dataclass(frozen=True)
class Perturbation:
    state: State
    kind: str                # "random" | "collision"
    changed: frozenset[str]  # ids of masked nodes whose atoms differ from the base state
```

- **Sources.** `ExplorationSource` runs `ExplorationCollector` into
  `<run_dir>/exploration.parquet` and reads it back; `TransitionsSource(path)` reads an existing
  file; both rebuild operator instances through `planner.operators`. `GeneratedSource` wraps a
  domain-specific sampler (`TaxiStateSampler`). Duplicate `(operator instance, state)` pairs are
  dropped.
- **Taxi validity.** Taxi on a free cell; each passenger is exactly one of waiting (at a depot
  other than its destination), riding, or delivered (at its destination); at most one riding.
- **`TaxiPerturber.perturb`.** Reads the state into a record (taxi cell; per passenger: status,
  cell, destination), resamples jointly every field whose node is masked, keeps fields whose node
  is kept, and retries until valid. Then the forced collisions: for each masked node and each
  object it covers, every value a kept node currently holds (the taxi's cell, the operator
  passenger's cell and destination, riding, delivered), each tried separately and skipped when it
  cannot be made valid. Static nodes are never perturbed.
- **`apply_only`** returns `state` with only the given nodes' atoms taken from `other`, or
  `None` when that is not a valid state. Attribution uses it.
- **Scope.** Base states for the pass/fail result come from the explored and transitions
  sources only: they are reachable by construction. A perturbed state is constructed, so the
  verifier checks `op.precondition_holds` on it. Pairs whose perturbed state satisfies the
  precondition are in scope and decide pass/fail. Pairs whose perturbed state is valid but
  violates it (for example another passenger riding) are tested too and reported under
  `unscoped`, as information only. `GeneratedSource` base states are always `unscoped`.
- **Precondition as a stand-in for reachability.** The scope is "reachable from the
  precondition"; the filter is "satisfies the precondition". They agree when the operator's own
  actions preserve the precondition until termination. The verifier measures this: the report
  has `precondition_escapes`, the number of explored non-terminated states where it does not
  hold. I expect 0 for targeted Taxi and more than 0 for untargeted. When it is not 0 the report
  says the filter is unreliable for that operator (decision 1).
- **Actions.** Only `op.actions` are enumerated.
- **Pair filter.** The verifier, not the perturber, drops pairs with `phi(s) != phi(s2)` and
  counts them. An abstraction with no node information (`none`, `dfoci`) is tested with every
  non-static node treated as masked, relying on this filter.
- **Test.** Every primitive action for each pair. `mode: exact` steps both states once with two
  generators built from the same seed and compares the four quantities. Before the run, 200
  state-action samples are stepped twice with different seeds; if any outcome differs, the run
  stops and asks for `mode: statistical`. That mode draws `n_samples` outcomes per state-action
  and runs a permutation test on total variation distance; a p-value below `alpha` is a
  violation. `fail_fast` stops an operator at its first violation.
- **Attribution.** Let C be the masked nodes on which the pair differs. First, for each node in
  C, apply only that node to `s` and re-test; any node that reproduces the violation alone is
  responsible. If none does, delta-debug C to a minimal subset that reproduces it. Subsets that
  give an invalid state are skipped and noted.

```python
@dataclass(frozen=True)
class Counterexample:
    operator: str; args: tuple[str, ...]; action: str
    state_a: State; state_b: State
    differing: tuple[frozenset[Atom], frozenset[Atom]]     # only in a, only in b
    outcome_a: SubtaskOutcome; outcome_b: SubtaskOutcome
    responsible: tuple[str, ...]                           # node ids
    source: str; kind: str; split: str      # split: "search" | "heldout" | "unscoped"
    def to_text(self) -> str

@dataclass(frozen=True)
class SplitReport:
    pairs_tested: int; pairs_rejected: int; random_pairs: int; collision_pairs: int
    violations: int
    violation_rate_upper_bound: float | None   # 3 / random_pairs when violations == 0
    counterexamples: tuple[Counterexample, ...]

@dataclass(frozen=True)
class OperatorReport:
    operator: str
    kept: tuple[str, ...]; masked: tuple[str, ...]
    abstract_states: int                        # distinct keys over the base states
    coverage: Mapping[str, NodeCoverage]        # per masked node
    precondition_escapes: int
    search: SplitReport; heldout: SplitReport        # in scope: pass/fail
    unscoped: SplitReport                           # information only

@dataclass(frozen=True)
class VerificationReport:
    domain: str; abstraction: str; seed: int; mode: str
    operators: tuple[OperatorReport, ...]
    @property
    def passed(self) -> bool
```

`NodeCoverage` holds the number of random and collision pairs that differed in that node, and a
status: `covered`, `static`, `no_groundings` (for example "other" nodes with one passenger) or
`never_contrasted`. The search set uses `seed_everything(seed)`, the held-out set
`seed_everything(seed + 10_007)`, the offset the run script already uses for evaluation.

**Script.** `python -m reprel.scripts.verify --config CFG [--dbn PATH] [--pairs N] [--seed K]
[--set ...] [--out DIR]`. Without `--dbn` it verifies the config's own abstraction, which is how
`none` and `dfoci` are checked. Writes `report.json`, `counterexamples.json`, `config.yaml` and
`meta.json` to `outputs/<name>/verify/seed_<k>/`. Exit code 0 when every operator passes, 1 on
violations, 2 on an invalid config or DBN file.

`VerificationConfig`: `pairs=2000`, `random_per_state=4`, `sources=("explored", "generated")`,
`explore_episodes=100`, `fail_fast=False`, `mode="exact"`, `n_samples=100`, `alpha=0.001`,
`max_depth=None`.

## 7. Interfaces others depend on (C)

**`render_nodes_for_prompt(nodes: LiftedNodes) -> str`**, for `pickup`:

```
Operator: pickup(P: passenger)
State at time t:
  n1   at(Taxi, Location)            any taxi, any location
  n2   at(P, Location)               the operator's passenger P
  n3   at(OtherPassenger, Location)  any passenger other than P
  ...
  n10  wall(Location, Dir)           static, never changes
  n11  action                        one of: north, south, west, east, pickup(P), dropoff(P)
State at time t+1:
  c1   at(Taxi, Location)
  ...
  c10  reward
  c11  terminated
Answer with JSON: every c-id as a key, each mapped to the list of n-ids it depends on.
```

Expected reply, validated by `dbn_from_json`:
`{"c1": ["n1", "n10", "n11"], "c2": ["n1", "n2", "n4", "n11"], ..., "c11": ["n4"]}`.

**`Counterexample.to_text()`**:

```
Operator pickup(p1), action pickup (untargeted Taxi).
The abstraction gives both states the same key, but the outcomes differ.
State A: taxi at l_7_0; p1 waiting at l_0_0, going to l_0_7; p2 waiting at l_7_5, going to l_0_0.
State B: as A, except p2 is waiting at l_7_0.
Outcome A: reward -1.1, operator not terminated; nothing changes.
Outcome B: reward 9.9, operator not terminated; p2 boards.
Responsible masked node: n3 at(OtherPassenger, Location).
```

State descriptions come from an optional `describe(state) -> str` on the perturber; the default
lists the non-static atoms.

**For each new domain:** primitive actions parameterised by objects; per operator, a
precondition and an action set written with role variables; set `static_predicates`; set `predicate_variants` for any predicate
with an `object` slot; implement `Perturber` (`perturb`, `apply_only`, `is_valid`) and register
it with `@register_perturber("<domain>")`; optionally a state sampler for `GeneratedSource`.

## 8. Open decisions

1. **Precondition as the reachability filter.** Use it as specified, and report
   `precondition_escapes` so a domain where the operator's actions can break its own
   precondition is visible (recommended). The alternative is a per-domain reachability oracle on
   the `Perturber`, which I would add only when a domain needs it.
2. **Untyped slots.** `predicate_variants` (recommended) or expand `object` over every type in
   `Domain.types` with no interface change. The second adds nodes that have no groundings
   (`at(Location,Location)`, `at(Dir,Location)`), which then appear in the LLM prompt and the
   coverage table.
3. **Other-object canonicalisation.** Multiset of per-object signatures (recommended), rejecting
   kept nodes with two "other" variables. A full canonical form for relations between anonymous
   objects is a graph-canonicalisation problem and is not needed for Taxi.
4. **Edge direction.** Parents are always "now" ids, including for `reward` and `terminated`,
   matching how D-FOCI writes `in(P,taxi) -> Ro` (recommended). Allowing "next" ids as parents of
   those two would be more literal about termination being read from the next state, at the cost
   of a second closure rule.
5. **File layout.** One file with all operators (recommended); the LLM returns one operator's
   object at a time.
6. **Comparing `terminated or done`** in addition to the three quantities in B1 (recommended,
   since the learner uses it). It cannot differ on its own in Taxi.
7. **Determinism.** A config `mode` plus the self-check (recommended), or a `Domain.deterministic`
   flag, which would be a third `Domain` addition.
8. **Stochastic test.** Permutation test on total variation distance, `n_samples=100`,
   `alpha=0.001`, numpy only (recommended). A chi-square test would need scipy. No stochastic
   domain exists yet, so this path is tested on a small synthetic domain defined in the tests.
9. **The 3/n bound** is computed over random pairs only (recommended): forced collisions are not
   draws from a distribution. Several perturbations share a base state, so the pairs are not
   independent and the bound is optimistic; the report says so.
10. **"Random plans" in B2.** I read this as random primitive actions under the planner's plans,
    which is what `ExplorationCollector` does. The Taxi planner always orders passengers by
    index. If you meant randomised passenger order, that needs a planner option.
11. **Scope of the condition.** B1 is per operator instance. Because one table is shared across
    instances, `pickup(p1)` and `pickup(p2)` could have equal lifted keys and different
    outcomes without any single-instance violation. Recommendation: per instance now, as
    specified, with a `cross_instance` option left for later and the limitation stated in the
    report.
12. **D1 is specific to Taxi.** The existing closure treats a role variable in a statement
    target as matching any relevant literal of that predicate; the node-based conversion is
    stricter. On Taxi the two agree. On another spec the DBN could keep fewer nodes; if that
    happens I will report it.

13. **Grounded action names.** Strings of the form `pickup(p1)`, parsed with `Atom.parse`, so
    `Action` stays `str` and transition logs need no schema change (recommended).
14. **Wrong-cell drop penalty.** The rebuild penalises it, the original does not (section 0).
    Recommendation: leave it alone on this branch and record it in the M0 summary. Fixing it in
    the same re-run would confound the targeted-actions comparison; if you want it fixed, it
    should be its own change with its own runs.
15. **`flat` under targeted actions.** It sees `4 + 2N` actions (recommended, since it has no
    operator to restrict it). The alternative, running `flat` on the untargeted domain, would
    compare methods on two different environments.

## 9. Tests

`test_dbn_nodes.py`: the Taxi table in section 3, for both operators; determinism across calls;
partition invariant on 500 states, 1 to 5 passengers; error for an `object` slot without
variants; an operator with two same-typed roles (synthetic domain); `render_nodes_for_prompt`
golden text.

`test_dbn.py`: JSON errors (unknown id, missing child, "now" id as key, "next" id as parent);
closure fixpoint and `max_depth` 0, 1, 2; `action` never returned; converter output for Taxi
equals a hand-written edge map; converter rejects a constant of a multi-object type; key is
unchanged under renaming and reordering other passengers; multiset distinguishes one from two
co-located others; kept node with two "other" variables rejected; existing `test_dfoci.py`
passes unmodified after the projection move.

`test_taxi.py`, `test_operators.py`, `test_agents.py`, `test_execution.py` (additions): targeted
dynamics for every action and every illegal case; untargeted dynamics unchanged (golden
transition log from the current commit); action list order for 1 to 5 passengers; operator
action grounding and the error for an unknown action; `precondition_holds` including the
empty-taxi negation; executor only ever issues `op.actions`; a table trained on 2 passengers
loads into a 5-passenger run.

`test_subtask.py`: `subtask_step` reward and flags for every Taxi action; executor transition
logs for a fixed seed identical before and after the refactor (golden file made from the
current commit).

`test_verification.py` (synthetic domains): equal-key filter; exact mode finds a planted
violation; determinism self-check trips on a stochastic domain; statistical mode separates a
planted difference from none; `fail_fast`; single-node attribution; delta-debug when two nodes
are jointly responsible; report arithmetic (3/n, coverage statuses, separate splits).

`test_taxi_verification.py`: `is_valid` on reset and rollout states; perturbations valid and
kept nodes untouched; each collision case produced when it is valid; `apply_only`.

Acceptance, `test_acceptance_dbn.py`:

| # | Test |
|---|---|
| D1 | converted DBN keys equal `dfoci` keys on 1,000 states per operator, 1 to 5 passengers, both action settings |
| D2 | targeted: the converted DBN passes for both operators, 1 to 5 passengers, search and held-out, with `precondition_escapes == 0` |
| D2u | untargeted: `drop` passes; `pickup` passes with 1 passenger and fails with 2 to 5, every counterexample attributed to other-passenger nodes (n3, n5, n7, n9) and at least one to n3 |
| D3 | targeted, removing n2 from c4's parents: counterexample attributed to n2 |
| D4 | targeted, 2 passengers, adding n3 to c4's parents: still passes, `abstract_states` larger |
| D5 | `none` passes with every pair rejected, which the report marks as vacuous; a DBN with no edges fails |
| D6 | the capacity limit is in the dynamics, not in `TaxiConfig`. Targeted: another passenger riding violates the precondition, so those pairs appear only under `unscoped`, where the test asserts a violation attributed to n5 |
| D7 | 20,000-step `reprel_dbn` and `reprel_dfoci` runs, 2 passengers, same seed: identical `metrics.csv` and transition logs |

The `unscoped` numbers are written to the report for every case and asserted only in D6.

`test_verify_script.py`: output files, exit codes 0, 1 and 2.

`uv run pytest`, `uv run ruff check .`, `uv run mypy reprel tests` before every commit.

## 10. Commits

1. `feat(core)`: `static_predicates`, `predicate_variants`; Taxi values; `Planner.operators`.
2. `feat(planning)`: `OperatorSpec.actions`, `OperatorInstance.actions`, `precondition_holds`.
3. `feat(domains)`: targeted Taxi actions behind `targeted_actions`; instance-level `actions`.
4. `feat(execution)`: executors and `AgentPool` use operator action sets; baselines updated.
5. `refactor(abstraction)`: move projection to `projection.py`; timing of `dfoci` before and
   after recorded in the commit message.
6. `feat(abstraction)`: lifted nodes and prompt rendering.
7. `feat(abstraction)`: `DBNSpec`, JSON loader, D-FOCI converter.
8. `feat(abstraction)`: closure.
9. `feat(abstraction)`: `DBNAbstraction`, `reprel_dbn` condition, Taxi DBN file and config.
10. `refactor(execution)`: `subtask_step`.
11. `feat(verification)`: sources, scope, condition, verifier, report.
12. `feat(verification)`: attribution.
13. `feat(domains)`: Taxi perturber and state sampler.
14. `feat(scripts)`: `verify` script.
15. `test`: acceptance tests; `docs`: README section, note in `results/taxi/README.md`.
16. `results(taxi)`: M5 re-run with targeted actions (section 11).

Merged into `dynamic_abstraction` with `--no-ff` after your review.


## 11. M5 re-run with targeted actions

Same settings as `results/taxi/README.md`: `eight` layout, alpha 0.1, gamma 0.99, epsilon
0.75 to 0.01 over 2000 episodes, tR 10, evaluation every 20k steps with 20 episodes, 5 seeds.

| experiment | conditions | steps |
|---|---|---|
| `taxi_p1` | flat, reprel_none, reprel_dfoci | 500k |
| `taxi_p2` | flat, reprel_none, reprel_dfoci | 1.5M |
| `taxi_p3` | reprel_none, reprel_dfoci | 1.5M |
| `taxi_transfer` | reprel_dfoci, stages 1 to 5 passengers | 1.9M in total |
| `taxi_p2_a001` (alpha 0.01) | flat, reprel_none, reprel_dfoci | 1.5M |

That is 60 runs. The driver that produced the committed results (`outputs/run_all.sh`) was
never committed, so I will write `scripts/run_taxi_m5.sh` with the exact commands and commit it.
I will time one seed of each experiment first and tell you the estimated total before starting
the rest.

Output: `results/taxi_targeted/` with the same plots and summary tables, plus a comparison with
`results/taxi/` per experiment: steps to 90% success, final success and return, zero-shot
transfer, and the number of post-convergence dips per seed. Any difference is reported as it is.
`flat` is expected to differ because its action set grows; I make no prediction for the others.
