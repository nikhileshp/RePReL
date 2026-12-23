# LARGO v2 on branch `largo-cmi`: proposed layout

Base: `feature/data-driven-check` at f8b7ce8 (Dec 11; it already contains
`feature/stochastic-data-driven`, so Fickle Taxi, Office and Box World are all here).
`master` and every existing branch stay as they are; the ICAPS runs keep using them.

Spec: `relational-cmi-refinement.html` (project files, `cdl/`).

## What stays (the RePReL substrate, trimmed)

```
reprel/core/        atoms, State, Domain + registry                      (as is)
reprel/domains/     taxi (+ fickle), office, boxworld, their HTN models  (adapters dropped)
reprel/planning/    OperatorSpec / OperatorInstance, GTPyhop planner     (as is)
reprel/agents/      tabular Q-learning, schedules, AgentPool             (as is)
reprel/execution/   executor, subtask semantics, flat baseline, train()  (as is)
reprel/logging/     transition logs, metrics CSV, run log                (as is)
reprel/abstraction/ Abstraction interface, none, dfoci                   (baselines only)
reprel/dfoci/       hand-written D-FOCI YAML per domain                  (baselines only)
reprel/seeding.py, reprel/config.py
```

## What goes (on this branch only)

- The old refinement is NOT deleted: `dynabs/`, `data_driven/`, `verification/` and the
  domain adapters are frozen under `reprel/legacy/` (imports rewritten, nothing else), used
  only by the equivalence check: the new loop with thr -> 0 on deterministic data must give
  the same graphs (Nick, Dec 12).
- `scripts/` (89 one-off experiment scripts), `NEXT_STEPS.md`, `plan/`, `docs/`, and
  `results/` (854 MB; still on the old branches), except what LLM initialization needs (below).

## LLM DBN initialization: kept (Nick, Dec 12)

- `reprel/llm_start/generate/` as is: prompts (exp1, exp1_v2, exp1_fickle, exp1_rewardparent), hand DBNs,
  `edges_to_dbn.py`.
- The code path that turns those prompts into starting DBNs moves to `reprel/llm_start/`:
  `dynabs/{generate,answer,endpoint,claude,pddl_start}.py`, the prompt rendering and
  transcript/replay revisers from `verification/{feedback,reviser}.py`, and
  `abstraction/{dbn,nodes}.py`. `starts.py` turns their DBNs into parents and priors pi.
- The generated starting DBNs and transcripts: `results/archive/dynabs/exp1/llm/*/{starts,transcripts}`
  and `results/archive/dynabs/exp1/starts/`, so old LLM starts can be replayed without new calls.
- All 94 test files. A new, small suite replaces them (below).

## What is new: `reprel/largo/`

One module per box of the spec's loop (Figure 6), smallest first.

| module | spec part | what it does |
|---|---|---|
| `scope.py` | "Other objects enter as aggregates" | lifted candidate set of an operator: argument atoms, ground variables, and the fixed aggregate language (exists / count, one relation hop). Action node optional (`use_action: bool`). |
| `table.py` | "Pooling groundings makes the tests lifted" | one integer-coded table per lifted operator; every grounding adds rows (Fig 3). Stores now-values, action, R, beta, next-values. |
| `stats.py` | "The threshold" | plug-in H and CMI from counts, df, `thr = df*log N - 2*log(pi/(1-pi))`, G-test alternative. Pure numpy, no domain code. |
| `graph.py` | Fig 1 | lifted DBN: parents per target, edge priors pi, `unroll()` from R and beta (new kept atom Y makes Y' a target). |
| `starts.py` | Fig 1 "Start" | empty / PDDL / PDDL ∪ LLM start -> (PA, pi). LLM pi = share of its proposals containing the edge, shrunk to 1/2; no prior = 0.1. |
| `cmi.py` | Modules 1-4, Fig 5 | grow-shrink per target (backward drop, then forward add); joint test `H(T|V,a) - H(T|S,a)`; full-conditioning necessity test; single-atom fix check. |
| `derived.py` | Modules 5-8 | node grammar (exists, count, count>=k over one hop), depth-1 enumerator, evaluate z on stored rows, gain vs `df*log N + lambda*|z|`, z' check, fewest-values tie-break; resolve and compress modes. |
| `proposer.py` | Modules 5-6 | LLM proposer: prompt from domain, operator, scope, failing target, conflict pairs; parses only formulas in the grammar. File-backed stub for tests. |
| `loop.py` | Fig 1, Module 9 | rounds: collect N steps on phi = Unroll(PA), pool, test, resolve / compress, stop rules (deterministic: stop and report leftover share; stochastic: joint test + compress empty + stable for k rounds). |
| `abstraction.py` | | phi from the graph, as an `Abstraction` the executor already accepts. |
| `settings.py` | | one frozen dataclass of every knob (N, k, pi defaults, lambda, test = bic / gtest, mode, use_action). |

Scripts: one entry point `reprel/scripts/largo.py` (run a config, write metrics and the
final graphs) plus `reprel/configs/largo_*.yaml`. Plotting kept in `reprel/scripts/plot.py`.

## New tests (`tests/`)

- `test_stats.py`: CMI of independent columns ~ df/2N; 2N*CMI calibrates to chi2(df);
  threshold values of Fig 2 (df=1, N=20000: pi=1/2 gives 9.9).
- `test_cmi.py`: synthetic XOR (chain-rule case: per-atom tests pass, joint test fails);
  backward phase removes a spurious parent once the real one is in.
- `test_table.py`: pooling three groundings gives one table, a 4th object reuses it.
- `test_derived.py`: the two-seat cab example; z3 (count >= 2) wins over z2 on fewer values,
  z1 (exists) is rejected.
- `test_loop.py`: deterministic Taxi, every start reaches the same graph; with thr -> 0 the
  result equals current LARGO's (the deterministic corollary).
- `test_smoke.py`: domains, planner and executor still run.

## Domains

`reprel/problems.py` sets up every domain (Taxi, Fickle Taxi, Office, Box World, Switches,
Grabber). CraftWorld will be ported from `nikhileshp/RePReL-domains` (`craftworld/`, gym) as a
relational domain, with a rule that needs an existential aggregate.

## Order of work

1. Delete and trim (one commit), suite green on the kept substrate.
2. `stats.py`, `table.py`, `graph.py`, `scope.py` with tests.
3. `cmi.py` + `loop.py` without derived nodes: reproduces current LARGO on Taxi.
4. `derived.py`, `proposer.py`: cab example, Box World "occupied".
5. Stochastic stop rule on Fickle Taxi.
