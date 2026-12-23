# D2L feature selection by weighted Max-SAT (k <= 40), 4x4 RDDL Taxi pickup(P) / drop(P)

Method: Frances, Bonet & Geffner, AAAI-21 (D2L), and Bonet, Frances & Geffner, AAAI-19. A
weighted Max-SAT picks the set of D2L features with the least total complexity that separates
good from bad transitions. The Good labels are fixed to exact Q*: an action is good when it is
optimal. Code: `reprel/rddl/taxi_d2l_maxsat.py`. GHN-side helpers are in
`/home/nick/Projects/third_party/taxi_ghn/rddl4x4_maxsat/` (`run_d2l.py`, `eval_features.py`,
`watch.sh`).

## Commands

```bash
D=/home/nick/Projects/third_party/taxi_ghn/rddl4x4_maxsat
PY=/home/nick/Projects/third_party/GHN/grl_env/bin/python
for op in pickup drop; do
  uv run python -m reprel.rddl.taxi_d2l export --op $op --dir $D                 # all exact states
  for s in walls_new_2p five_2p; do uv run python -m reprel.rddl.taxi_d2l export --op $op --set $s --dir $D; done
  uv run python -m reprel.rddl.taxi_d2l_maxsat pool --op $op --roots 100        # stratified sample -> $D/$op/pool
  # literal k = 40 run (pickup only; killed at 8 GB, see below)
  (cd $D && ./watch.sh 8000000 9000 pickup/pool/run_k40.log -- $PY run_d2l.py --dir pickup/pool --max-concept-size 40 --dist-bound 40 --timeout 7200)
  # complete pool at k = 12 (the same sample, copied to pool_k12)
  (cd $D && ./watch.sh 3000000 9000 $op/pool_k12/run.log -- $PY run_d2l.py --dir $op/pool_k12 --max-concept-size 12 --dist-bound 12 --timeout 7200)
  uv run --with python-sat python -m reprel.rddl.taxi_d2l_maxsat select --op $op --pool pool_k12
  uv run python -m reprel.rddl.taxi_d2l_maxsat symcheck --op $op --pool pool_k12
  for d in $op test_walls_new_2p/$op test_five_2p/$op; do
    (cd $D && $PY eval_features.py --dir $d --features <repo>/results/rddl_taxi/d2l_maxsat/$op/selected_chg.txt --out sel_chg --jobs 8)
  done
  uv run python -m reprel.rddl.taxi_d2l_maxsat score --op $op
  uv run python -m reprel.rddl.taxi_d2l_maxsat generalize --op $op
  uv run python -m reprel.rddl.taxi_d2l_maxsat fewshot --op $op    # taxi_fewshot.CHECKPOINTS = 0..50000 step 1000
done
# check: drop at k = 15 (complete; 61,702 features)
uv run --with python-sat python -m reprel.rddl.taxi_d2l_maxsat select --op drop --pool pool_k15 --out results/rddl_taxi/d2l_maxsat/k15_check
```

## Feature pool: k = 40 run as given, and the certificate

* **Sample.** Per operator: 8 instances (4 layouts x 2 groundings). Each contributes 100 live
  states drawn uniformly (seed 0) plus all of their successors. That gives 2,829 states for
  pickup and 2,574 for drop, against 23,808 / 7,936 exact states. Running k = 40 on the full
  exact-state sample was not feasible, so this is the sampling fallback.
* **Literal run (`--complexity-bound 40 --dist-complexity-bound 40 --timeout 7200`, pickup).**
  Concept layers 0-3 completed (7 + 30 + 240 + 6,803 concepts). During layer 4 the process
  reached 8 GB RSS and the watchdog killed it after 13 min. No feature matrix was written. A
  120 s timeout test showed the next problem: with 16,215 concepts, distance-feature generation
  forms every start x end x role-restriction triple and has no timeout, so it would not finish
  either. The literal k = 40 pool cannot be built on this machine.
* **k = 12, run to completion.** Concept generation reached its fixpoint (layer 7 empty) with
  no timeout. Pickup: 10,778 features (518 distance), 297 s, 0.6 GB. Drop: 8,111 features
  (478 distance), 215 s, 0.5 GB.
* **Why the k = 12 optimum is also the k = 40 optimum.** The pickup optimum costs 12 and the
  drop optimum costs 11. Any selection that uses a feature of complexity above 12 already costs
  more than that. The k = 12 pool contains every feature of complexity 12 or less, so no larger
  pool can contain a cheaper solution. The caveat is D2L's own rule of pruning features whose
  values on the sample duplicate a simpler feature; that rule applies in the same way at any k.
  The result is stored as `certificate_k40` in `selection.json`.
* **k = 15 check.** Drop: 61,702 features, fixpoint reached. The optimum is the same cost 11
  with an equivalent feature (the same distance with its ends swapped), and `dir` stays UNSAT.
  Loading that matrix took 9 GB. Pickup at k = 15 reached its concept fixpoint (126,419 concepts).
  It was killed twice during distance-feature generation: first by the watchdog at 4 GB, then
  stopped by hand after 17 min at 4.1 GB. Selecting on a matrix that size would need more than
  12 GB, and the k = 12 certificate already settles pickup.

## Encoding and solver (deviations from the published method)

* **Solver.** python-sat RC2 run via `uv run --with python-sat`; it is not a project
  dependency. D2L's own pipeline calls open-wbo, which GHN does not ship. D2L's C++ `cnfgen` was
  not used because its Good(s,s') variables and V-descending clauses (2)-(5) let the solver
  choose the good transitions. Here Good is fixed to the exact-Q* optimal actions, so those
  clauses are dropped. What remains is D2L's clauses (6)/(7) and (8) and the soft
  `not Select(f)` clauses weighted by complexity. Separation uses D2L's
  `are_transitions_d1d2_distinguished`.
* **Lazy pair generation.** This follows D2L's incremental refinement: add one clause per
  good/bad equivalence class that is still unseparated, re-solve, and stop when none is left.
  That point is the optimum over all pairs of the sample. Pickup took 3 rounds (9 transition-pair
  and 3 goal-pair clauses); drop took 4 rounds (7 and 4).
* **Transitions.** These are the rows of `taxi_propose.load_rows` (actions kept after pruning).
  Inapplicable pickup/drop actions are kept as bad self-loops (s' = s), whereas D2L's PDDL sample
  has no such transitions. Goal clauses (8) cover goal versus non-goal states across instances.
* **Infinite distances.** An infinite distance stays non-zero (INF), as in the D2L C++ code.
  `eval_features.py` writes it as -1 and the loader maps it back to INF. GRL and the k = 9 rows
  instead map INF to 0.
* **Validation on all training states.** The selected features were evaluated on all states by
  GHN's evaluator, whose values match featuregen on the sampled states exactly. Every one of the
  81,408 pickup and 27,136 drop transitions is separated: no unseparated good/bad class and no
  unseparated goal/non-goal pair.

## Selected features

| op | variant | features (complexity) | cost |
|---|---|---|---|
| pickup | chg (D2L) | `Bool[empty]` (1), `Dist[Exists(Inverse(at),taxi);adj;Exists(Inverse(at),Exists(in_g,<universe>))]` (11) = taxi-to-P distance | 12 |
| drop | chg (D2L) | `Bool[empty]` (1), `Dist[Exists(Inverse(dest),delivered_g);adj;Exists(Inverse(at),taxi)]` (10) = taxi-to-dest(P) distance | 11 |
| both | dir | UNSAT | - |
| both | dir_num (diagnostic, d1 on exact values) | UNSAT | - |

`dir` is UNSAT at every k. In all of the `dir_num` conflicts (pickup 41/41, drop 147/147), one
of the 8 rotations or reflections of the grid maps the good transition's state onto the bad
one's, with P and the other passenger keeping their roles (`dir_unsat_symmetry.json`). DL
features see only `adj`, so they cannot tell such states apart, while the move offset differs
between them. Every `dir` solution is also a `dir_num` solution, so `dir` is UNSAT as well.

## Scores (training, four_walls_2p; `scores.json`)

phi `num` = the selected features' values; `qual` = [f != 0] (the conditions of D2L rules).
psi `chg` = signs of change (D2L effects); `dir` = name + move offset. Action names are always
part of the abstract action, as in `taxi_propose.score`.

| op | phi/psi | abstract states | unsafe (abstract) | ground share in unsafe |
|---|---|---|---|---|
| pickup | num/chg | 8 | 0 | 0 |
| pickup | qual/chg | 2 | 0 | 0 |
| pickup | num/dir | 8 | 6 | 0.922 |
| pickup | qual/dir | 2 | 1 | 0.931 |
| drop | num/chg | 8 | 0 | 0 |
| drop | qual/chg | 2 | 0 | 0 |
| drop | num/dir | 8 | 6 | 0.922 |
| drop | qual/dir | 2 | 1 | 0.931 |

## Zero-shot (`generalize.json`; transfer semantics of `taxi_generalize`)

| op | phi/psi | walls_new_2p optimal / success | five_2p optimal / success |
|---|---|---|---|
| pickup | num/chg | 1.0 / 1.0 | 0.921 / 0.776 |
| pickup | qual/chg | 1.0 / 1.0 | 1.0 / 1.0 |
| drop | num/chg | 1.0 / 1.0 | 0.921 / 0.776 |
| drop | qual/chg | 1.0 / 1.0 | 1.0 / 1.0 |

With `num`, distances 7 and 8 on the 5x5 map never occur in training, which costs 7.9% of
coverage. The success column is `TestMDP.success` of the transfer initialisation, where unseen
(x, b) pairs get the mean value.

## Few-shot (`fewshot_steps.json`)

Checkpoints run from 0 to 50,000 environment steps in steps of 1,000, seeds 0-2. Success is the
mean over seeds; the full curves and the optimal-share curves are in the JSON.

* **num/chg.** Transfer: 1.0 at every checkpoint, except five_2p at step 0 (0.776). Scratch:
  0.0 at step 0 (0.071 for drop walls, 0.053 for drop five), then 1.0 from step 1,000 on.
* **qual/chg.** Only 2 abstract states. Transfer starts at 1.0, and scratch is at 1.0 from step
  1,000. Both later dip to 0.38-0.69 at some checkpoints, because Q-learning oscillates over the
  aliased "distance > 0" state. Final success is 1.0 except pickup five_2p scratch, where seed 2
  ends at 0.053 (mean 0.684).
