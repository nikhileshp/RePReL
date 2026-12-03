# Code map of the data-driven work and the pipeline it uses

Read-only survey of branch `feature/data-driven-check` at commit `47cca7e`. Nothing was
changed, moved or created except this file. Signatures are copied from the code; "called by"
is taken from the import statements. Line counts are of the files at that commit.

The main fact to keep in mind while reading: **the data-driven loop is not connected to the
rest of the pipeline.** It reads stored rows after training and returns a list of variable
names. It does not read a DBN or D-FOCI object, does not write one, and nothing it finds goes
back to the learner. Section 3 says where each step lives and where a step is missing.

## 1. Tree

```
reprel/
  core/                      atoms, State, queries, Domain interface and registry
    atoms.py  state.py  query.py  domain.py
  domains/                   Taxi only
    taxi.py                  the simulator
    taxi_layouts.py          grids
    taxi_planning.py         operator specs (pickup, drop), HTN methods, planner factory
    taxi_adapter.py          what Taxi gives the verifier (legal states, listing)
  planning/
    operators.py             OperatorSpec, OperatorInstance
    planner.py               Planner interface
    htn_gtpyhop.py           GTPyhop planner
    registry.py              planner factories by domain name
  abstraction/
    abstraction.py           Abstraction interface and registry
    none.py                  full-state key
    dfoci.py                 D-FOCI statements, closure (unrolling), projection
    nodes.py                 node generator (candidate variables of an operator)
    dbn.py                   two-slice DBN over nodes, closure (unrolling), text parser
    node_abstraction.py      key from a kept set of nodes
  agents/
    q_learning.py            tabular Q-learner
    agent_pool.py            one learner per operator name
    schedules.py             exploration schedules
  execution/
    subtask.py               one subtask step (reward, completion, failure)
    executor.py              RePReL executor
    evaluation.py            train() and evaluate()
    flat.py  options.py  explore.py  results.py
  verification/              the verifier that sets state (not used by the loop)
    verifier.py              sampling verifier
    perturb.py               builds second states that differ in hidden nodes
    attribution.py           reduces a violating pair to responsible nodes
    report.py                Counterexample, OperatorReport, coverage statuses
    sources.py               base states, determinism check
    adapter.py               DomainAdapter protocol and registry
    exceptions.py            policy for violations through other objects
    counters.py              cost counters
    ground.py                exact solver of one subtask (value iteration)
    refine.py                automatic add-and-prune loop on a kept set
    bank.py                  store of counterexamples
    feedback.py              every prompt text for the LLM
    reviser.py               the LLM call
    llm_refine.py            LLM loop: LLM writes edges, verifier tests them
  data_driven/               the data-driven check (this programme)
    rows.py                  ground steps, lifter, summary variables, random logs
    synthetic.py  taxi.py    per-domain hints for the lifter
    instrument.py            Candidate, Table, conflict rule on row objects
    mixed.py                 rule per target, support, blame loop on row objects
    citest.py                G statistic and permutation test
    trajectory_test.py       per-trajectory test (dropped after it failed)
    stochastic.py            one test per target and masked variable
    score.py                 score on row objects
    coded.py                 rows as integer codes, hook that fills them from training
    stored.py                rows on disk, operator calls, determinism check
    coded_check.py           cells, per-target check and score on coded rows
    loop.py                  the add-and-retest loop (first version and frozen version)
    coverage.py              comparison counts, exploration floor schedule
    exact.py                 answer key: violating cells by listing states (sets state)
    reach.py                 reset states and states reachable by stepping
    truth.py                 answer key: true parents by brute force (sets state)
    stats.py                 binomial and bootstrap intervals
  dfoci/taxi.yaml            hand-written D-FOCI for Taxi
  configs/*.yaml             run configs (Taxi only)
  config.py                  RunConfig and its blocks
  logging/                   runlog.py, transitions.py, metrics.py
  scripts/                   run, explore, verify, ground_check, refine, llm_refine, plot, common
  seeding.py
scripts/                     experiment scripts (not a package; they import each other by name)
  data_driven_truth.py                 answer key for the toy domains
  data_driven_e0.py  data_driven_e0b.py  data_driven_e0b_locked_by_step.py
  compare_data_driven_e0c.py  classify_data_driven_e0c.py
  data_driven_e1_truth.py  data_driven_e1_column_check.py
  data_driven_e1.py  data_driven_e1b_rows.py  data_driven_e1b.py
  data_driven_e1c.py  data_driven_e1d.py
  data_driven_e2_rows.py  data_driven_e2.py
  summarise_data_driven_e0.py  summarise_data_driven_e0b.py  summarise_data_driven_e1.py
Generate/                    LLM material from the earlier work
  prompts/  dbn/  responses/  edges_to_dbn.py
tests/
  synthetic_domains.py       Switches, Noisy, Grabber (toy domains live in tests/)
```

## 2. Modules

### 2.1 `reprel/data_driven/`

No module outside `reprel/data_driven/` imports this package. Its only callers are the
scripts in `scripts/` and the tests.

| module (lines) | what it does | main signatures | called by |
|---|---|---|---|
| `rows.py` (271) | Ground steps, the lifter that turns them into lifted rows, the three summary variables, random logs | `GroundStep(trajectory_id, step_id, state, action, next_state, env_reward, done)`; `DomainHints(lift_action, agent_cell, object_cell)`; `LiftedRow(trajectory_id, step_id, operator, args, now, action, next, reward, done, step)`; `Lifter(domain, spec, nodes, semantics, hints=None, *, on_cell="any")` with `instances(state, *, in_scope=True)`, `values(state, op)`, `lift(step, op)`, `rows(steps)`; `collect_random(domain, n_steps, rng) -> list[GroundStep]` | every other module of the package; all collection scripts |
| `synthetic.py` (42) | Lifter hints for the toy domains | `lift_named_action(action, roles)`; `SWITCHES_HINTS`; `cell(state, thing)`; `grabber_hints(hand="hand")` | `taxi.py`, toy-domain scripts |
| `taxi.py` (39) | Lifter hints for Taxi and a lifter with one extra control variable | `taxi_hints()`; `TaxiControlLifter(Lifter)`; `OTHERS_IN_TAXI` | Taxi scripts |
| `instrument.py` (260) | A candidate (parents per target) and the conflict rule on a table of row objects | `Table(columns, rows)`; `Candidate(parents)` with `kept()`, `targets()`, `without(column)`, `with_extra(column, own_parents)`; `Conflict`; `Report`; `outcome(row, target, table)`; `group_rows(table, candidate, target)`; `check(table, candidate) -> Report` | `mixed`, `stochastic`, `score`, `coded_check`, `loop`, `truth` (constants), toy-domain scripts |
| `mixed.py` (348) | Rule per target, support for a conflict, blame loop, on row objects | `support(pairs) -> int`; `Blame`; `ColumnTest`; `Round`; `MixedReport`; `check_mixed(table, candidate, rng, *, set_aside=False, force_test=False, permutations=1000, draws=5, max_added=3)`; private `_exact(target, free, profiled)`, `_loop(...)` | `coded_check` and `loop` (both import the private `_exact`); toy follow-up script |
| `citest.py` (104) | Conditional independence test | `g_statistic(groups, column, outcome) -> float`; `permutation_test(group_keys, trajectories, column, outcome, rng, *, permutations=1000, thin=True) -> float \| None` | `mixed`, `stochastic`, `coded_check`, `loop`, `trajectory_test` |
| `trajectory_test.py` (90) | Test on one record per trajectory per group; failed its prediction and is no longer used in decisions | `trajectory_test(group_keys, trajectories, column, outcome, rng, *, permutations=1000)` | `mixed` |
| `stochastic.py` (58) | One test per target and masked variable | `TestResult(target, column, p_value)`; `independence_tests(table, candidate, rng, *, permutations=1000, thin=True)` | first toy script |
| `score.py` (72) | Score on row objects: held-out errors plus size | `Score(errors, size, unseen, held_out_rows)` with `total`; `score(table, candidate, *, free_columns=frozenset(), held_out=0.2, seed=0)` | tests only |
| `coded.py` (125) | Rows as integer codes; hook that fills them from the executor's logger slot | `Example`; `CodedRows(columns, own_columns, actions, ...)` with `add(row, in_scope)`, `arrays()`; `LearnerHook(domain, lifter, table)` with `log(record)` | `stored`, `coded_check`, `loop`, Taxi scripts |
| `stored.py` (143) | Rows on disk; operator calls; determinism check on raw steps | `Determinism` with `add(state, action, outcome)`, `summary()`; `Call`; `CallHook(domain, lifter, table)` with `log(record)`; `save_rows(path, table, extra=None)`; `load_rows(path) -> (CodedRows, arrays, extra)` | Taxi scripts |
| `coded_check.py` (457) | On coded rows: cells with two outcomes, per-target check, score | `View(table, arrays, rows, columns)` with `project(columns)`, `outcome(target)`, `example(row)`, `code(row)`; `describe(example, operator)`; `cell_conflicts(view, kept, operator) -> dict`; `check_coded(view, candidate, operator, seed, *, permutations=1000, draws=5, max_added=3, max_examples=2) -> dict`; `score_coded(view, candidate, free_columns, *, held_out=0.2, seed=0) -> dict` | `loop`, Taxi scripts |
| `loop.py` (375) | The add-and-retest loop on a log fed in order | `cell_codes(view, kept)`; `cell_blames(view, kept, operator, seed, *, permutations=1000, draws=5, with_tests=True) -> dict`; `run_loop(table, arrays, rows, start, addable, operator, seed, *, every=1000, permutations=1000, draws=5) -> dict`; `run_waiting_loop(table, arrays, rows, start, addable, operator, seed, *, every=1000, min_test_rows=50, permutations=1000, draws=5) -> dict` (the frozen loop) | `data_driven_e1b.py` (`run_loop`), `data_driven_e1c.py` and through it `data_driven_e1d.py` (`run_waiting_loop`), `data_driven_e2.py` (`cell_codes`) |
| `coverage.py` (155) | How often a hidden variable was compared; exploration floor | `FloorSchedule(inner, floor)`; `greedy_pairs(sides, used=None)`; `comparisons(group, value, trajectory, sub=None)`; `old_coverage(group, value, min_rows=5)`; `groups_with_two_values(group, value)` | the two exploration scripts |
| `exact.py` (221) | Answer key for Taxi: violating cells of a kept set by listing states. **Sets state.** | `CachedLifter(Lifter)`; `Witness`; `CellCount(cells, violating)`; `ExactTable` with `count(kept, rows=None)`, `witness(entry)`, `entries_of(allowed)`; `build_table(domain, lifter, states, *, follow=True)` | `data_driven_e1_truth.py`, `data_driven_e1.py`, `data_driven_e2.py` |
| `reach.py` (82) | Reset states of Taxi and states reachable by stepping | `taxi_reset_states(domain)`; `check_reset_states(domain, listed, draws, seed)`; `reachable(domain, starts)` | `data_driven_e1_truth.py` |
| `truth.py` (167) | Answer key for the toy domains: true parents by brute force. **Sets state.** | `Truth` with `extended()`; `derive_truth(domain, lifter, states, *, in_scope, draws=1, seed=0)` | `data_driven_truth.py` |
| `stats.py` (68) | Intervals for the tables | `binomial_interval(k, n, level=0.95)`; `bootstrap_interval(values, rng, *, resamples=10000, level=0.95)` | summarisers, `data_driven_e1b.py` |

### 2.2 The existing pipeline

| module (lines) | what it does | main signatures | called by |
|---|---|---|---|
| `abstraction/nodes.py` (371) | **Node generator**: the candidate variables of an operator, by rule from its parameters and the predicate signature | `Node` with `matches(atom, binding, types)`; `NodeSet` with `get(text)`, `state_nodes()`, `static_nodes()`; `generate_nodes(spec, predicates, objects, *, static=frozenset(), slot_types=None)`; `sample_states(domain, rng, n=200)`; `build_node_sets(domain, operators, *, states=None, seed=0) -> dict[str, NodeSet]` | `dbn`, `node_abstraction`, verifier, `scripts/common.py`, `data_driven/rows.py`, every data-driven collection script |
| `abstraction/dbn.py` (213) | **DBN code**: two-slice DBN over a node set, its closure, a JSON loader and a parser for LLM text | `DBN(nodes, parents)` with `edges()`, `with_edges(edges)`, `kept(max_depth=None)`; `make_dbn(nodes, parents, *, aliases=None)`; `load_dbn(path, nodes, *, aliases=None)`; `parse_edges(text, nodes, *, aliases=None)` | `scripts/common.py`, `verification/llm_refine.py`, `verification/feedback.py`, `scripts/llm_refine.py`. **Not called by `reprel/data_driven/`.** |
| `abstraction/dfoci.py` (363) | **D-FOCI and its unrolling**: statements, closure, projection of a state to a lifted key | `Statement`; `OperatorParents`; `DFOCISpec` with `from_yaml(path)`, `relevant_literals(operator, roles=None, max_depth=None)`; `load_dfoci(name)`; `DFOCIAbstraction(spec, *, signature=None, max_depth=None)` with `abstract(state, op)`, `project(state, op)` | `scripts/common.py` (`build_abstraction`), the executor through the `Abstraction` interface |
| `abstraction/node_abstraction.py` (118) | Key from a kept set of nodes per operator | `NodeAbstraction(kept, node_sets, *, other_names="kept")` with `with_kept(operator, kept)`, `abstract(state, op)` | verifier, `refine`, `llm_refine`, `scripts/common.py` |
| `abstraction/abstraction.py` (41) | Interface and registry | `Abstraction.abstract(state, op) -> Hashable`; `register_abstraction(name)`; `make_abstraction(name, **config)` | all abstractions, executor |
| `execution/subtask.py` (110) | One subtask step: reward, completion, failure | `SubtaskSemantics`; `SubtaskOutcome`; `subtask_step(domain, op, state, action, rng, semantics=DEFAULT_SEMANTICS)` | executor, verifier, exact solver. `data_driven/rows.py` takes `SubtaskSemantics` and recomputes the outcome itself |
| `execution/executor.py` (201) | **Executor** | `ExecutorConfig` with `semantics`; `RePReLExecutor(domain, planner, abstraction, pool, config=None)` with `run_episode(rng, epsilon, learn, logger=None, initial_state=None)` | `scripts/common.py` (`build_runner`); Taxi data-driven scripts through `build_runner` |
| `execution/evaluation.py` (105) | Training loop and evaluation | `train(runner, rng, *, total_steps, eval_every, eval_episodes, eval_epsilon, schedule, eval_rng=None, logger=None, on_eval=None, max_idle_episodes=100, initial_eval=False, step_offset=0, episode_offset=0)`; `evaluate(runner, rng, episodes, epsilon)` | `scripts/run.py`, Taxi data-driven collection scripts |
| `agents/q_learning.py` (111), `agent_pool.py` (40), `schedules.py` (37) | **Learner** | `QLearningAgent(n_actions, alpha=0.01, gamma=0.99)` with `act(key, rng, epsilon)`, `update(key, action, reward, next_key, *, terminal)`; `AgentPool(factory)` with `get(operator)`; `LinearSchedule`, `ConstantSchedule` | executor, `scripts/common.py`, `data_driven/coverage.py` (schedule base class) |
| `planning/operators.py` (110), `planner.py` (27), `htn_gtpyhop.py` (121), `registry.py` (46) | **Planner** and operator model | `OperatorSpec` with `instantiate(args)`, `applicable(...)`; `OperatorInstance` with `is_terminated(state)`, `precondition_holds(state)`, `subtask_reward(...)`; `Planner.plan(state, goal)`; `GTPyhopPlanner(operators, methods, root_task, ...)`; `register_planner(domain)`, `make_planner(domain, *, terminal_reward)` | executor, verifier, lifter |
| `domains/taxi.py` (206), `taxi_planning.py` (114), `taxi_layouts.py` (77) | Taxi simulator, its operators and planner | `TaxiDomain(config=None, **overrides)` with `reset(rng)`, `step(state, action, rng)`; `PICKUP`, `DROP`; `make_taxi_planner(terminal_reward=1.0)` | `scripts/common.py`, `data_driven/reach.py`, `data_driven/taxi.py` |
| `domains/taxi_adapter.py` (187), `verification/adapter.py` (90) | **Domain adapters** for the verifier | `DomainAdapter` protocol: `is_valid(state)`, `argument_values(state, atom, index)`, `describe(state)`; `EnumerableAdapter.enumerate_states()`; `register_adapter(domain)`, `make_adapter(domain)`; `TaxiAdapter(domain)` | verifier, exact solver, the answer-key scripts |
| `verification/verifier.py` (587) | **Verifier**: sampling check that sets state | `Verifier(domain, planner, adapter, node_sets, semantics=DEFAULT_SEMANTICS, *, pairs=2000, per_state=4, explore_episodes=100, max_violation_rate=0.01, max_counterexamples=50, seed=0)` with `verify(spec, abstraction, kept=None, focus=None) -> OperatorReport` | `refine`, `llm_refine`, `bank`, `scripts/verify.py`, `scripts/common.py`; `data_driven_e1.py` as a reference only |
| `verification/perturb.py` (386), `attribution.py` (93), `sources.py` (137), `report.py` (246), `exceptions.py` (110), `counters.py` (55), `bank.py` (121) | Parts of the verifier | `DefaultPerturber`; `attribute(...)`; `explored_states(...)`, `is_deterministic(...)`; `Counterexample`, `OperatorReport`; `ExceptionPolicy`; `Counters`; `CounterexampleBank` | verifier, refinement loops |
| `verification/ground.py` (567) | **Exact checker** of the existing code: value iteration on one subtask | `solve_subtask(domain, op, starts, semantics, gamma, counters, tol=1e-9, max_states=2000000) -> GroundSolution`; `dominance_report(solution, abstraction, gamma, kind=None)`; `ExactSolutions(...)` with `solution(op)`, `dominated(cx)` | `scripts/ground_check.py`, `scripts/common.py`, `data_driven_e1b.py` (best actions) |
| `verification/refine.py` (451) | Automatic loop on a kept set with the verifier: add, then prune | `refine(verifier, spec, initial, *, policy=None, prune_orders=3, seed=0, max_iters=50, other_names="kept") -> RefineResult`; `confirm(...)` | `scripts/refine.py`, `llm_refine`, `feedback` |
| `verification/llm_refine.py` (349), `feedback.py` (317), `reviser.py` (240) | LLM loop, prompts, LLM call | see section 5 | `scripts/llm_refine.py`, `scripts/common.py` |
| `scripts/common.py` (316) | Builders from a `RunConfig` | `build_domain`, `build_planner`, `build_schedule`, `build_pool`, `build_dbn_abstraction`, `build_abstraction`, `build_verifier`, `find_operator`, `build_policy`, `build_reviser`, `load_prompt_text`, `build_runner` | every script in `reprel/scripts/`, Taxi data-driven scripts |
| `config.py` (365) | Frozen config blocks and YAML loading | `RunConfig`, `ExecutorSettings`, `VerificationConfig`, `LLMConfig`, `load_config(path, overrides=None)`, `parse_overrides(items)` | all scripts |
| `logging/runlog.py` (227), `transitions.py` (199) | Run logs; transition records | `run_log(script, out_dir, argv=None)`, `traced`, `note`; `TransitionRecord`, `TransitionLogger` | everything; the data-driven hooks stand in for `TransitionLogger` |

### 2.3 `scripts/` for the data-driven work

Each script has `run(...)` and `main(argv=None)` and writes a run log. They are not a
package: one script imports another by bare module name, which works only when run as
`uv run python scripts/<name>.py` from the repository root.

| script (lines) | what it does | imports from other scripts |
|---|---|---|
| `data_driven_truth.py` (117) | True parents on the toy domains | none (imports `tests.synthetic_domains`) |
| `data_driven_e0.py` (290) | Toy domains: random logs, every candidate, conflict rule and tests | none (imports `tests.synthetic_domains`) |
| `data_driven_e0b.py` (310) | Toy domains again with the rule per target | `data_driven_e0` |
| `data_driven_e0b_locked_by_step.py` (132) | One count on the Switches logs | `data_driven_e0` |
| `compare_data_driven_e0c.py` (220), `classify_data_driven_e0c.py` (150) | Compare two sets of stored records | none |
| `data_driven_e1_column_check.py` (112) | Compare the two definitions of one summary variable | `data_driven_e0` |
| `data_driven_e1_truth.py` (218) | Taxi answer key: reset states, reachable states, violating cells | none |
| `data_driven_e1.py` (401) | Taxi: random logs and training runs with the hook; cells, per-target check, score; settings (`config`, `lifter_for`, `KEPT`, `candidates`) | none |
| `data_driven_e1b_rows.py` (264) | Collect the same logs again and store the rows | `data_driven_e1` |
| `data_driven_e1b.py` (914) | Six analyses on stored rows, the first loop among them | `data_driven_e1` |
| `data_driven_e1c.py` (323) | The frozen loop on stored rows (`loop_task`) | `data_driven_e1`, `data_driven_e1b` |
| `data_driven_e1d.py` (194) | The frozen loop on new seeds | `data_driven_e1`, `data_driven_e1b`, `data_driven_e1c` |
| `data_driven_e2_rows.py` (220) | Training runs with an exploration floor; stores rows | `data_driven_e1`, `data_driven_e1b_rows` |
| `data_driven_e2.py` (262) | Comparison counts per stored log | `data_driven_e1`, `data_driven_e1b`, `data_driven_e2_rows` |
| `summarise_data_driven_e0.py` (714), `..._e0b.py` (724), `..._e1.py` (994) | Tables and verdicts from stored records | none |

## 3. The current loop, step by step

"The loop" is `run_waiting_loop` in `reprel/data_driven/loop.py`, driven by `loop_task` in
`scripts/data_driven_e1c.py`. It exists for Taxi `pickup` only.

1. **Starting abstraction of the learner.** `build_runner` (`reprel/scripts/common.py`) calls
   `build_abstraction`, which for condition `reprel_dfoci` builds `DFOCIAbstraction` from
   `reprel/dfoci/taxi.yaml`. The config is made by `config()` in `scripts/data_driven_e1.py`
   from `reprel/configs/taxi_reprel_dfoci.yaml` plus fixed overrides.
2. **Abstract state of the learner (unrolling).** `DFOCISpec.relevant_literals(operator,
   roles, max_depth)` computes the closure; `DFOCIAbstraction.project(state, op)` applies it;
   the executor calls `abstraction.abstract(state, op)` twice per step. Depth: `max_depth` is
   `None` in every config, so the closure runs to a fixpoint. The DBN path has its own
   unrolling, `DBN.kept(max_depth)`, used only by condition `reprel_dbn` and the LLM loop.
3. **Starting set of the loop.** A tuple of variable names written in a script: `STARTS` in
   `scripts/data_driven_e1b.py` (`H`, `N2`, `positive`). It was copied by hand from
   `taxi.yaml`. No code derives it from the D-FOCI or from a DBN. **The loop itself does no
   unrolling**: its kept set is a flat list. Only the per-target check has a closure,
   `Candidate.kept()` in `instrument.py`.
4. **Node list.** `build_node_sets(domain, planner.operator_specs)` in `abstraction/nodes.py`,
   called by `lifter_for` in `scripts/data_driven_e1.py`.
5. **Collecting steps.** Training: `train(...)` with a hook passed as `logger`; the executor
   calls `hook.log(record)` once per environment step. `CallHook.log` (`stored.py`) or
   `LearnerHook.log` (`coded.py`). Random logs: `collect_random` (`rows.py`).
6. **Building and lifting rows.** `Lifter.lift(step, op)` and `Lifter.values(state, op)` in
   `rows.py`. Own and global variables come from the node set (kinds `role` and `global`).
   **Summary variables are defined in `Lifter.values`**: `others:required`,
   `others:on_agent_cell` (needs `DomainHints.agent_cell` and `object_cell`; rule chosen by
   `on_cell`), `others:count` (capped by `COUNT_CAP = 3`). The control variable
   `others:in_taxi` is added by `TaxiControlLifter.values` in `taxi.py`.
7. **Coding and storing rows.** `CodedRows.add` (`coded.py`); `save_rows` and `load_rows`
   (`stored.py`). In-scope flag: `op.precondition_holds` inside the hook.
8. **Determinism check.** `Determinism.add` (`stored.py`), filled by `CallHook.log`.
9. **Selecting rows and variables.** `View(table, arrays, rows, columns)` in `coded_check.py`;
   `loop_task` passes `arrays["scope"]` as the rows and `lifted(table)` (from
   `data_driven_e1b.py`) as the variables that may be added.
10. **Conflict rule (cells with two outcomes, support two).** `cell_conflicts` in
    `coded_check.py`, with `_pair_support`, which calls `support` in `mixed.py`. The cell and
    outcome codes are computed a second time by `cell_codes` in `loop.py`.
11. **Missing edge found directly.** `cell_blames(..., with_tests=False)` in `loop.py`, which
    calls the private `_exact` of `mixed.py`. `run_waiting_loop` keeps those with support of
    two or more and picks the largest support.
12. **Missing edge found by test.** `cell_blames(..., with_tests=True)` in `loop.py`:
    `permutation_test` and `g_statistic` from `citest.py`, labelled by `_label` in
    `coded_check.py`. `run_waiting_loop` applies the three waiting rules (seen once, fewer
    than 50 rows, tie in G).
13. **Adding the variable.** `kept.append(...)` inside `run_waiting_loop`. That is the whole
    update: a Python list grows. **No DBN, D-FOCI file, abstraction object or Q-table is
    changed.** The function returns a dict with `final`, `additions`, `waits`.
14. **Per-target check, coverage and score.** Not part of the loop. `check_coded` in
    `coded_check.py` (coverage is computed inside it, per masked variable and target);
    `score_coded` in the same file. Row-object versions: `check` (`instrument.py`),
    `check_mixed` (`mixed.py`), `score` (`score.py`). The comparison counts are in
    `coverage.py`.
15. **Exact check.** `build_table` and `ExactTable.count` in `exact.py`, run by
    `scripts/data_driven_e1_truth.py`; results are read from `truth.json`. Best actions use
    `solve_subtask` from `verification/ground.py`. Both set state and serve as answer keys.

**Where settings are set**

| setting | value | where |
|---|---|---|
| check interval | 1,000 steps | default argument `every` of `run_waiting_loop` and `run_loop`; no caller overrides it |
| rows before the test may choose | 50 | default argument `min_test_rows` of `run_waiting_loop` |
| support two | 2 | literal `>= 2` in `loop.py` (four places, two in each loop) and `coded_check.py` (three places); no constant |
| test level | 0.05 | constant `LEVEL` in `mixed.py`; repeated as `LEVEL` in two summarisers |
| permutations, draws | 1,000 and 5 | default arguments in `loop.py`, `coded_check.py`, `mixed.py`; constants `PERMUTATIONS`, `DRAWS` in three scripts |
| tie in G | 1e-9 | literal in `run_waiting_loop` |
| rows for coverage | 5 | constant `MIN_ROWS` in `instrument.py` and again in `coverage.py` |
| cap of `others:count` | 3 | constant `COUNT_CAP` in `rows.py` |
| additions per target | 3 | default argument `max_added` |
| joint search, group size | 300, 3 | constants `JOINT_SEARCH` (`instrument.py`), `MAX_GROUP` (`truth.py`) |
| held-out share | 0.2 | default argument of `score` and `score_coded` |
| rule for `others:on_agent_cell` | `"required"` | argument in `lifter_for` (`scripts/data_driven_e1.py`); the class default is `"any"` |
| operator, start sets, seeds, step counts, passengers, floors | | module constants in the scripts |
| training | | `reprel/configs/taxi_reprel_dfoci.yaml` plus overrides in `config()` |

None of the data-driven settings is in a config file, and `RunConfig` has no block for them.

## 4. Coupling

**Reaching into internals**
- `coded_check.py` and `loop.py` import the private `_exact` from `mixed.py` and feed it a
  stand-in row type (`_Row`), with `type: ignore` at the calls.
- `loop.py` imports the private `_label` and `_Row` from `coded_check.py`; `mixed.py` and
  `trajectory_test.py` import the private `_codes` from `citest.py`.
- `scripts/data_driven_e1.py` reads `lifter._nodes`; `exact.py` writes `other._cache`.
- `View` copies the internal dicts of `CodedRows`.
- Thirteen scripts import the private `_git_hash` from `reprel/logging/runlog.py`.
- `scripts/check_kept_set.py` imports private `_acted_on` and `_fixable` from
  `verification/refine.py`.

**Duplicated code**
- Two row representations with parallel code: row objects (`Table`, `check`, `check_mixed`,
  `score`) and coded rows (`View`, `check_coded`, `score_coded`).
- Three blame loops: `mixed._loop`, `coded_check._loop`, and `run_loop` /
  `run_waiting_loop`. `run_loop` is the unfrozen first version and is still in the file.
- Cell and outcome codes are built in `cell_conflicts` and again in `cell_codes`.
- `LearnerHook` and `CallHook` repeat the same row-building lines.
- `Lifter.lift` recomputes the subtask reward and ending that `subtask_step` defines.
- Greedy pairing exists as `support` (`mixed.py`) and `greedy_pairs` (`coverage.py`).
- The kept sets `KEPT` and the three variable names are written in both
  `data_driven_e1.py` and `data_driven_e1_truth.py`; `summarise_data_driven_e1.py` has its
  own copy of the names.
- Two closures over parents: `DBN.kept` and `Candidate.kept`. Two unrollings for the
  learner: `DFOCISpec.relevant_literals` and `DBN.kept`.

**Hard-coded domain or variable names in general code**
- `coded_check.describe` drops atoms with predicate `wall`.
- `CallHook.log` (`stored.py`) looks up the atom `delivered(<first argument>)`.
- `synthetic.cell` assumes a predicate `at(thing, place)`; Taxi's hints reuse it.
- `reach.py` is in the general package and imports `TaxiDomain`.
- The three summary variables and their names are fixed inside `Lifter`; a new summary
  variable needs a subclass (as `TaxiControlLifter` does).
- `build_planner` and `build_runner` in `scripts/common.py` have Taxi branches.
- Scripts hard-code `pickup`, `at(taxi,Location)`, `at(P,Location)`, `in(P,taxi)`, the cell
  `('l_7_0', 'l_0_0')` and `locked(S)`.

**Structure**
- Functions of the check and the loop return nested plain dicts, not typed records; the
  summarisers depend on their key names.
- Scripts import each other in a chain four deep
  (`e1d -> e1c -> e1b -> e1`), so shared settings live in experiment scripts.
- The toy domains live in `tests/synthetic_domains.py` and are imported by scripts.
- The loop runs on stored rows and takes boolean row masks and step numbers; it has no
  entry point that takes one new row or one new batch.

**Global state**
- `RNG = np.random.default_rng(0)` at module level in `scripts/data_driven_e1b.py`.
- `_ACTIVE` list in `logging/runlog.py`; GTPyhop's module-level state (existing, known).
- `RePReLExecutor.episode_counter` is mutable state on the executor.
- `CodedRows` is a mutable dataclass.

## 5. What exists, and where

| item | exists? | where |
|---|---|---|
| LLM client | yes, in the existing code; not used by the data-driven code | `reprel/verification/reviser.py`: `Reviser` protocol, `EndpointReviser(EndpointConfig)` (OpenAI-compatible chat endpoint, key read from an environment variable), `RecordedReviser`, `TranscriptReviser(directory, inner)` (stores and replays every call; with `inner=None` a person fills in the answer file). Built by `build_reviser` in `scripts/common.py` from the `llm` config block. No run against a real endpoint is recorded in this branch's results. |
| Prompt templates | yes | `reprel/verification/feedback.py`: `SETUP`, `TASK`, `REVISION`, `render_prompt`, `render_counterexample`, `render_round_prompt`, `render_feedback`. Hand-written text in `Generate/prompts/` (`taxi_rules.txt`, `taxi_pickup.txt`, `taxi_drop.txt`, `taxi_predicates.txt`, and three older prompt files), loaded by `load_prompt_text`. The counterexamples they render are the verifier's; nothing renders a data-driven conflict. |
| Parsing of LLM output | yes | `parse_edges(text, nodes, *, aliases=None)` in `reprel/abstraction/dbn.py` (an `EDGES` section of `Now x -> Next y` lines); retry on a parse error in `_Caller.ask` in `verification/llm_refine.py`. Also `Generate/edges_to_dbn.py`. |
| Multiple DBN candidates | no | `llm_refine` holds one DBN and only adds edges to it. The data-driven scripts check several hand-written `Candidate` objects side by side (`candidates()` in `data_driven_e1.py`, `all_candidates()` in `data_driven_e1b.py`), but nothing generates, ranks or selects among them. |
| Score | yes, computed and reported only | `score` in `data_driven/score.py` and `score_coded` in `data_driven/coded_check.py`: held-out errors plus number of kept variables. No code chooses anything by it. |
| Removal of variables | only with the verifier | `refine` in `verification/refine.py` prunes kept nodes in several orders. The data-driven loop only adds. `Candidate.without(column)` removes a variable to build a test candidate. |
| Q-table split or merge | none | `QLearningAgent` has `state_dict` and `load_state_dict` only. `NodeAbstraction.with_kept` returns a new abstraction; nothing carries table entries over. |
| Expert queries | none as a designed step | The nearest thing is `TranscriptReviser(directory, None)`, where a person writes the LLM's answer by hand. |
| Office or other domains in the data-driven code | none | Data-driven code covers Taxi `pickup` and the toy domains Switches, Noisy and Grabber. Taxi `drop` has a spec and a DBN file but no data-driven run. No Office code exists on this branch (the word appears in no file under `reprel/`, `scripts/` or `tests/`). |

Starting DBN files that exist: `Generate/dbn/taxi/pickup.json`, `Generate/dbn/taxi/drop.json`,
`Generate/dbn/pickup.json`, and copies in `tests/data/taxi_dbn/`.

## 6. Tests

Run with `uv run pytest` from the repository root. 497 tests in 52 files; all pass at this
commit. Measured on this machine: **356 s for the whole suite, 67 s for the eight data-driven
files** (`uv run pytest tests/test_data_driven*.py`). The slowest are
`test_golden.py` (42 s), one test in `test_data_driven_exact.py` (29 s) and tests in
`test_refine.py` (19 s and 13 s). `CLAUDE.md` still says 160 tests and 45 s.

**Data-driven (60 tests)**

| file | tests | covers |
|---|---|---|
| `test_data_driven.py` | 19 | lifter (variables, role swap, in-scope rows, failure as an ending, rows reproduce from ground states), random collection from reset only, `Candidate.kept` closure, conflict rule (missing parent, joint, unexplained), `score`, G statistic and permutation test, thinning, brute-force truth on Switches |
| `test_data_driven_mixed.py` | 6 | support, exact rule with support, switch to the test on mixed outcomes, set-aside variant equals the first instrument |
| `test_data_driven_coded.py` | 6 | coded check equals the row-object check, removed parent found, summary target never blamed, `score_coded` equals `score`, borderline label |
| `test_data_driven_loop.py` | 6 | `run_loop` and `run_waiting_loop` add a masked parent and add nothing to the true parents, `cell_blames` agrees with `cell_conflicts`, save and load, determinism check |
| `test_data_driven_exact.py` | 6 | exact cells equal the existing exact check, the two rules for `others:on_agent_cell`, reset states, reachable states, the control variable |
| `test_data_driven_coverage.py` | 6 | floor schedule, greedy pairs equal `support`, comparison counts, old coverage |
| `test_data_driven_stats.py` | 7 | intervals, `independence_tests` |
| `test_data_driven_trajectory_test.py` | 4 | the per-trajectory test |

Not covered by a test: the waiting rules of `run_waiting_loop` (seen once, fewer than 50
rows, tie in G), the choice by test, `CallHook` call records, and every script in `scripts/`.

**Existing pipeline (437 tests)**

| area | files | tests |
|---|---|---|
| core | `test_atoms`, `test_state`, `test_query`, `test_domain`, `test_core_domain_free`, `test_seeding` | 62 |
| domains | `test_taxi`, `test_taxi_adapter`, `test_synthetic_domains`, `test_adapter` | 53 |
| planning | `test_operators`, `test_planner` | 28 |
| abstraction | `test_dfoci`, `test_nodes`, `test_dbn`, `test_node_abstraction`, `test_none_abstraction` | 58 |
| agents and execution | `test_agents`, `test_execution`, `test_options`, `test_subtask` | 43 |
| verifier and refinement | `test_verification`, `test_perturb`, `test_attribution`, `test_exceptions`, `test_sources`, `test_ground`, `test_refine`, `test_review_fixes` | 101 |
| LLM path | `test_llm_refine`, `test_reviser`, `test_feedback`, `test_taxi_prompt` | 36 |
| scripts, config, logs | `test_scripts`, `test_common`, `test_config`, `test_verify_script`, `test_ground_script`, `test_refine_script`, `test_llm_refine_script`, `test_runlog`, `test_transitions` | 54 |
| end to end | `test_golden`, `test_acceptance_taxi`, `test_smoke` | 2 collected (`test_acceptance_taxi` collects none) |

The LLM tests use `RecordedReviser`; none calls a real endpoint.

## 7. My view

Three changes that would make the split into generate, unroll, evaluate and update easiest:

1. **One model object through all stages.** Today the learner uses a D-FOCI, the LLM loop a
   `DBN`, the per-target check a `Candidate` and the loop a list of names. Make the loop take
   and return a `DBN` (it already has `with_edges` and `kept`), and build the learner's key
   from it with `NodeAbstraction`. Then "unroll" is one function, `DBN.kept`.
2. **One evaluate interface on coded rows.** Keep `View`; make `cell_conflicts`,
   `cell_blames` and `check_coded` return typed records; move `_exact`, `support` and `_label`
   into one public module; retire `run_loop` and the row-object duplicates into tests.
3. **Split `run_waiting_loop` into "evaluate at step n" and "decide"**, and move its
   settings and the Taxi constants out of the scripts into one frozen settings object and a
   per-domain file (hints, operator, start set).

What would make it hard:

- Summary variables are not nodes, so a `DBN` cannot name `others:on_agent_cell` today, and
  `NodeAbstraction` cannot put it in a key. This is the main obstacle to change 1.
- The loop adds a variable to a cell, not an edge to a target; turning an addition into
  edges needs a rule that does not exist yet.
- Nothing says what happens to Q-table entries when the key changes mid-training.
- The frozen loop's results depend on row order and random seeds per check; any refactor
  needs a test that reproduces the stored loop records exactly.
