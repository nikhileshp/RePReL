# M7 — Learning D-FOCI structure from exploration logs (design)

Status: draft for review. Branch `feature/m7-structure` (from `master` at c8e2b75).
Companions: `2026-10-06-reprel-design-spec.md` (§1 layout, §7 exploration, §8 logs),
`2026-10-06-m0-original-reprel-summary.md` (§3 D-FOCI statements).

## 0. Goal and success criteria

Replace the hand transcription of the paper's Table 1 with statements learned from the
per-operator exploration logs that `ExplorationCollector` already writes. The learner is a
deterministic rule learner in the style of Pasula, Zettlemoyer and Kaelbling (2007), the NDR
learner the design spec names; an adapter to Tom Silver's reference NDR implementation is used
once, as an external agreement check.

Deliverables:
1. `reprel/structure/` — rule representation, learner, export to `DFOCISpec`, comparison.
2. `reprel/dfoci/taxi_learned.yaml` (`source: learned`), loadable by the existing abstraction.
3. `scripts/learn_structure.py` and `results/structure/README.md`.

Done when, on Taxi:
- the learned relevant set of every operator (`DFOCISpec.relevant_literals`) contains the hand
  spec's relevant set, and every extra literal is explained in the write-up;
- `taxi_reprel_dfoci` on 2 passengers with the learned spec matches the hand-spec learning
  curve (5 seeds, same protocol as `results/taxi`);
- the learned spec is stable from some number of exploration episodes on (data-efficiency sweep).

Out of scope: Office and Box World (their hand specs are on the unmerged M6 branch; the learner
is domain-agnostic and will be run on them after the merge), probabilistic effects, learning
the operators' termination conditions (they are planner knowledge, copied from `OperatorSpec`).

## 1. What is learned

A D-FOCI statement `{I_1..I_k} -> T` (optionally scoped to an operator) says the target literal
at t+1 is a function of the influences at t. In a deterministic domain this is exactly a
precondition/effect rule: a lifted *context* (an action atom such as `move(Dir)`, or an
operator head such as `pickup(P)` whose roles bind the logged `args`), a conjunction of lifted
preconditions, and one lifted effect on the target. The learner therefore produces a rule set
per (context, target predicate) and the exporter rewrites each rule as a statement whose
influences are the rule's preconditions plus the context's action atom.

Targets: every predicate that changes in some logged transition, plus `R` (the reward, whose
"effect" is its numeric value). Reward rules learned on the global action slices become
`reward_parents`; reward rules learned on an operator slice become that operator's
`reward_parents`. `termination_parents` are copied from the operator's termination condition.

## 2. Package `reprel/structure/`

```
reprel/structure/
  __init__.py       learn_structure(), export_spec(), compare_specs(); __all__
  rules.py          Rule, RuleSet, LiftedTransition; lift(), covers(), consistent()
  learn.py          learn_rules(): deterministic ZPK search per (context, target)
  export.py         rules -> DFOCISpec (renaming, reward/termination parents, YAML)
  compare.py        edge- and closure-level precision/recall, markdown report
  external/
    __init__.py
    ndr_adapter.py  State/transition <-> PDDLGym literals; run tomsilver/ndr; NDRSet -> RuleSet
```

### 2.1 `rules.py`

- `LiftedTransition`: a logged `TransitionRecord` with a *binding* (object -> variable) for the
  context's arguments (operator `args` -> role names, action args -> `Dir`), the state as ground
  atoms, the effect on one target as a lifted literal (`add at(taxi,L2)`, `del in(P,taxi)`,
  `none`, or for `R` the reward value). Objects not bound by the context or the effect stay
  ground until a rule's preconditions introduce an existential variable for them.
- `Rule(context: Atom, preconditions: tuple[Literal,...], effect: Effect)`.
- `covers(rule, lt) -> bool`: the preconditions unify with `lt.state` under the context
  binding (typed, via `core.atoms.unify`; negative literals hold when no ground atom unifies).
- `RuleSet.consistent(data)`: every covered transition's effect equals the rule's effect
  (lifted equality: the same literal schema with the same role/context variables; existential
  variables in effects are free). A transition covered by no rule is "unexplained".
- Candidate literals for a rule come from the depth-1 deictic neighbourhood of its bound
  objects: positive literals over atoms in the state that mention a bound object, negative
  literals over predicates all of whose arguments are bound. One more level is added only
  when the search cannot make a rule set consistent (paper bound k = 2).

### 2.2 `learn.py`

Greedy search following the ZPK pseudocode, deterministic special case:

```
learn_rules(context, target, examples, max_depth=2) -> tuple[Rule, ...]
  rules = []
  while an uncovered example remains:
      ExplainExamples: seed a rule from it with its full depth-1 neighbourhood;
                       if the seed is not pure, retry with depth 2; if still not pure,
                       keep it whole and flag it `conflict`
      DropLits:        remove literals one at a time while the rule stays pure and
                       still covers its seed (negatives first)
      retire every example the rule covers
```

"Pure" means every example the rule covers carries the rule's label; it replaces the
likelihood-minus-size score of the noisy algorithm, which has nothing to trade off when
outcomes are deterministic. Splitting is implicit: the blocked and unblocked moves become
two seeds with complementary `wall` literals.

Static atoms are kept where they matter: without `wall(L1,Dir)` the `move(Dir)` rule has two
effects on `at(taxi,·)` (moved / unchanged), so the split on `wall` is forced. Because the
test is on *lifted* coverage, a ground-level shortcut (location + direction determine the
wall) cannot drop it.

### 2.3 `export.py`

- One statement per rule, `influences = preconditions ∪ {context action atom}`,
  `target = effect literal`, `operator` set for operator-scoped rules.
- One statement per rule (several statements may share a target; the closure already
  handles that). Variables: roles keep the operator's names; action variables and
  existentials are typed names (`Dir1`, `Location2`), shared within a statement exactly as
  the hand YAML shares `L1` between `at(taxi,L1)` and `wall(L1,Dir)`; the closure renames
  them apart per statement itself. Types are recorded in `types`.
- A rule learned identically (after canonical renaming) in every operator's slice and
  mentioning no role is emitted once as a global statement; anything else is operator-scoped.
- `reward_parents` and `operators[op].reward_parents` from the `R` rules;
  `operators[op].termination_parents` from `OperatorSpec.termination`.
- `source: learned`, plus `learned_from: {log: ..., episodes: ..., git: ...}` (new optional key,
  ignored by the loader's key check — add it to the allowed keys).

### 2.4 `compare.py`

Two views, each with precision, recall and the explicit extra/missing lists:
- edges: `(operator or global, target predicate) <- influence predicate`;
- closure: `relevant_literals(op)` for each operator, literals canonicalised as
  `(pred, arg roles with existentials -> V0, V1 ...)`, which is what the abstraction keys on.
`compare_specs(hand, learned) -> CompareReport` with `to_markdown()`.

### 2.5 `external/ndr_adapter.py`

- `third_party/ndr/` is a gitignored clone of github.com/tomsilver/ndr (no licence file,
  nothing copied into the repo). Requires `pddlgym`; installed as an optional extra
  `[external]` in `pyproject.toml`.
- Converts our transitions to its `(state, action, effects)` tuples (PDDLGym `Literal`s,
  `Anti` for deletions), runs `run_main_search(..., search_method="greedy")`, converts each
  determinised `NDR` back into a `Rule`, and feeds the same `export`/`compare` code.
- Imported lazily; `tests/test_ndr_adapter.py` skips when the clone or `pddlgym` is absent.

## 3. Core change

`Domain.action_atom(action: Action) -> Atom`, default `Atom(action, ())`. `TaxiDomain`
overrides it: `north/south/west/east -> move(<dir>)`, `pickup -> pickup()`,
`dropoff -> dropoff()`. `dir` objects already exist in every Taxi state.

## 4. Script, data, experiments

- `scripts/learn_structure.py --logs outputs/taxi_explore/seed_0/transitions.parquet
  --domain taxi --out reprel/dfoci/taxi_learned.yaml [--compare taxi] [--episodes N]`
  writes the spec and prints/saves the compare report. `--episodes` truncates the log for the
  data-efficiency sweep.
- Data: `taxi_explore.yaml` as is (2 passengers, 200 episodes, 1 seed).
- Runs: `taxi_reprel_dfoci.yaml --set abstraction.spec=reprel/dfoci/taxi_learned.yaml
  domain.num_passengers=2` (the loader already accepts a path), 5 seeds, plotted against the
  existing hand-spec curves from `results/taxi/metrics`.
- Sweep: learn at 25, 50, 100, 200 episodes; report when the closure stops changing.
- External: one agreement table (edges and closure) between our learner and tomsilver/ndr on
  the 200-episode log.
- Write-up: `results/structure/README.md` (same shape as `results/taxi/README.md`).

## 5. Tests

- `test_rules.py`: lifting with role/action bindings, `covers` with negative literals, lifted
  effect equality.
- `test_learn.py`: 3-cell chain domain with one wall (hand-built transitions); expected rule
  sets for `move` and for a `pick` action; reward rules; alpha trade-off on a redundant literal.
- `test_export.py`: rules -> spec -> YAML -> spec round trip; renaming apart; learned_from key.
- `test_compare.py`: metrics on two known specs with one extra and one missing edge.
- `test_structure_taxi.py`: run the learner on a 30-episode in-memory exploration log;
  hand relevant set ⊆ learned relevant set for `pickup` and `drop`; `move` statement includes
  `wall`. Marked slow if it exceeds ~5 s.
- `test_ndr_adapter.py`: skipped without the clone.

## 6. Risks and expected deviations

- Two passengers at one depot: `pickup` boards the lowest-index undelivered passenger, so the
  learner will likely add a deictic rule with a non-role passenger (`in(Q,taxi)`). The hand
  spec ignores this case deliberately (its comment says so). Keep it, report it.
- Reward parents: the hand spec gives `R` the movement parents only and ignores pickup/drop
  rewards; the learner will attach pickup/drop reward rules to the operator slices. Expected
  to enlarge the operator relevant sets by literals already in them.
- Search cost: the deictic neighbourhood of a Taxi state is small (one taxi, two passengers,
  four walls per cell); 200 episodes of 2-passenger data is ~10^5 transitions, so coverage
  checks must be vectorised per predicate or the log subsampled per context. Decide in the
  plan after a timing spike on 20 episodes.
- Branch base: `master`, not M6. Rebase onto master after M6 merges; nothing in M7 touches
  the domain files M6 adds.
