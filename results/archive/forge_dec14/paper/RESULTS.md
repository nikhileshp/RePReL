All FORGE paper results so far, by question (Q1 Safety, Q2 Compactness, Q3 Sample efficiency, Q4 Generalization): tables (Markdown) and plots, built only from saved results.

Regenerate: `uv run --with matplotlib --with numpy python reprel/scripts/forge_results.py`

Definitions: *Final* = mean success of the last 5 evaluations (20 episodes each), mean ± SD over seeds; *Last* = last evaluation only; *Steps to 0.9* = median first step with success ≥ 0.9 (seeds that reach it).

# State each line gets (per operator)

| line | Taxi pickup(P) | Taxi drop(P) | Box World pick_key(K) | Box World unlock(L) |
|---|---|---|---|---|
| FORGE: invented predicates | at(P), at(taxi), wrong_pickup_here = undelivered Q≠P on taxi's cell (r5; r1-r3 never passed) | at(taxi), dest(P) | key_offset(K) = (dr, dc), neighbor(Dir,K), neighbor(Dir,Sensed) | lock_offset(L) = (dr, dc), neighbor(Dir,L), neighbor(Dir,Sensed) |
| Offset + sensors (hand-written) | -- | -- | offset(K), neighbor(Dir,Sensed) (same partition as FORGE) | offset(L), neighbor(Dir,Sensed) |
| Grammar replace / TRIM fixed | at(P), at(taxi), ∃Q,L. at(Q,L) ∧ at(taxi,L) ∧ ¬delivered(Q) | at(taxi), dest(P) | at(K), at(agent), neighbor(Dir,K), neighbor(Dir,Sensed) (= Discard of at(Lock)) | at(L), at(agent), neighbor(Dir,L), neighbor(Dir,Sensed) |
| Refine+Drop | at(P), at(taxi) | at(taxi), dest(P) | = TRIM fixed | at(agent), neighbor(Dir,L) (audited: loses 84%; refinement keeps at(Key), never at(L)) |
| Refine only (model-irrelevant) | + at(Q), dest(Q) of every other passenger | at(taxi), dest(P) | + positions of all other objects | at(Key), at(agent), neighbor(Dir,L) |
| Expert-written (D-FOCI) | at(taxi), at(P), in(P,taxi) | at(taxi), dest(P), in(P,taxi), delivered(P) | neighbor(Dir,C) x8, agent-at, direction(K,Dir) | neighbor(Dir,C) x8, agent-at, direction(L,Dir) |
| No derived nodes | at(P), at(taxi) | at(taxi), dest(P) | at(K), at(agent), neighbor(Dir,K) | at(L), at(agent), neighbor(Dir,L) |
| Grounded | per pickup(p_i): at(p_i), at(taxi) | per drop(p_i): at(taxi), dest(p_i) | per pick_key(k_i): at(agent), at(k_i) | per unlock(l_i): at(agent), at(l_i) |
| No abstraction | full ground state | | | |

Sources: results/forge/proposer/boxworld_haiku/final_spec.json, results/forge/proposer/taxi_haiku/forge_state.json,
results/largo/substitute/taxi/state.json, results/largo/dqn_features/boxworld.json, reprel/dfoci/*.yaml.
Office World: every abstraction except No abstraction gives the same partition (already fixed-size).


# Q1 Safety: does each abstraction keep an optimal action in every state it merges?

Exact audit: Q* by value iteration on every reachable ground state from planner start states (seed 0 layouts), every action. A ground state *loses the optimal action* if its abstract state has no action optimal for all its members.

**Box World pick_key(K), 2 boxes.** 1213 start states from planner episodes (seed 0), 3043 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| Expert-written | 478 | 82 (2.7%) | 0.400 | 76.1% | 1.392 |
| Grammar replace / TRIM fixed-size | 1867 | 0 (0.0%) | 0.000 | 3.3% | 0.404 |
| Refine only (model-irrelevant) | 3043 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Keep, refined from expert-written | 3043 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| No derived nodes (restricted language) | 1127 | 285 (9.4%) | 0.203 | 52.1% | 0.994 |
| Grounded | 1829 | 173 (5.7%) | 0.203 | 33.9% | 0.994 |
| FORGE: invented predicates (offset + sensors) | 1124 | 0 (0.0%) | 0.000 | 5.4% | 0.404 |
| offset + sensors + at(agent) | 1867 | 0 (0.0%) | 0.000 | 3.3% | 0.404 |

**Box World unlock(L), 2 boxes.** 1049 start states from planner episodes (seed 0), 1916 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| Expert-written | 236 | 525 (27.4%) | 0.404 | 76.1% | 1.406 |
| Grammar replace / TRIM fixed-size | 1084 | 0 (0.0%) | 0.000 | 4.3% | 0.799 |
| Refine only (model-irrelevant) | 1916 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Keep, refined from expert-written | 1916 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| No derived nodes (restricted language) | 808 | 91 (4.7%) | 0.201 | 32.1% | 1.004 |
| Grounded | 1208 | 72 (3.8%) | 0.201 | 24.4% | 1.004 |
| FORGE: invented predicates (offset + sensors) | 605 | 0 (0.0%) | 0.000 | 6.7% | 0.799 |
| offset + sensors + at(agent) | 1084 | 0 (0.0%) | 0.000 | 4.3% | 0.799 |

**Box World pick_key(K), 3 boxes.** 999 start states from planner episodes (seed 0), 2706 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| Expert-written | 772 | 58 (2.1%) | 0.400 | 67.2% | 1.406 |
| Grammar replace / TRIM fixed-size | 2060 | 0 (0.0%) | 0.000 | 2.3% | 0.404 |
| FORGE: invented predicates (offset + sensors) | 1353 | 0 (0.0%) | 0.000 | 4.5% | 0.791 |
| offset + sensors + at(agent) | 2060 | 0 (0.0%) | 0.000 | 2.3% | 0.404 |

**Box World unlock(L), 3 boxes.** 1035 start states from planner episodes (seed 0), 2096 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| Expert-written | 469 | 246 (11.7%) | 0.404 | 69.0% | 1.392 |
| Grammar replace / TRIM fixed-size | 1394 | 0 (0.0%) | 0.000 | 2.5% | 0.799 |
| FORGE: invented predicates (offset + sensors) | 860 | 0 (0.0%) | 0.000 | 4.0% | 0.799 |
| offset + sensors + at(agent) | 1394 | 0 (0.0%) | 0.000 | 2.5% | 0.799 |

**Taxi pickup(P), 3 passengers.** 633 start states from planner episodes (seed 0), 1485 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| Expert-written | 220 | 0 (0.0%) | 0.000 | 5.1% | 20.385 |
| Grammar replace / TRIM fixed-size | 231 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Refine only (model-irrelevant) | 1320 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Keep, refined from expert-written | 1320 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| No derived nodes (restricted language) | 220 | 0 (0.0%) | 0.000 | 5.1% | 20.385 |
| Grounded | 330 | 0 (0.0%) | 0.000 | 4.4% | 20.385 |

**Taxi pickup(P), FORGE invented predicate, 3 passengers.** 633 start states from planner episodes (seed 0), 1485 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| Expert-written | 220 | 0 (0.0%) | 0.000 | 5.1% | 20.385 |
| Grammar replace / TRIM fixed-size | 231 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |

**Taxi pickup(P), FORGE invented predicate, 4 passengers.** 782 start states from planner episodes (seed 0), 2420 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| Expert-written | 220 | 0 (0.0%) | 0.000 | 4.3% | 20.385 |
| Grammar replace / TRIM fixed-size | 228 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |

**Taxi drop(P), 3 passengers.** 391 start states from planner episodes (seed 0), 550 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| Expert-written | 220 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Grammar replace / TRIM fixed-size | 220 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Refine only (model-irrelevant) | 220 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Keep, refined from expert-written | 220 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| No derived nodes (restricted language) | 220 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Grounded | 495 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |

**Box World, Refine+Drop audit, 2 boxes, pick_key(K).** 1213 start states from planner episodes (seed 0), 3043 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| Expert-written | 478 | 82 (2.7%) | 0.400 | 76.1% | 1.392 |
| Refine+Drop | 1867 | 0 (0.0%) | 0.000 | 3.3% | 0.404 |
| Refine only (model-irrelevant) | 3043 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |

**Box World, Refine+Drop audit, 2 boxes, unlock(L).** 1049 start states from planner episodes (seed 0), 1916 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| Expert-written | 236 | 525 (27.4%) | 0.404 | 76.1% | 1.406 |
| Refine+Drop | 164 | 1612 (84.1%) | 0.412 | 86.9% | 1.598 |
| Refine only (model-irrelevant) | 1916 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |

**Box World, Refine+Drop audit, 3 boxes, pick_key(K).** 999 start states from planner episodes (seed 0), 2706 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| Expert-written | 772 | 58 (2.1%) | 0.400 | 67.2% | 1.406 |
| Refine+Drop | 2060 | 0 (0.0%) | 0.000 | 2.3% | 0.404 |
| Refine only (model-irrelevant) | 2706 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |

**Box World, Refine+Drop audit, 3 boxes, unlock(L).** 1035 start states from planner episodes (seed 0), 2096 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| Expert-written | 469 | 246 (11.7%) | 0.404 | 69.0% | 1.392 |
| Refine+Drop | 186 | 1746 (83.3%) | 0.412 | 88.2% | 1.598 |
| Refine only (model-irrelevant) | 2096 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |

**Office pickup(X).** 442 start states from planner episodes (seed 0), 13184 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| Expert-written | 213 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Grammar replace / TRIM fixed-size | 213 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Refine only (model-irrelevant) | 213 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Keep, refined from expert-written | 213 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| No derived nodes (restricted language) | 213 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Grounded | 213 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |

**Office deliver(X).** 614 start states from planner episodes (seed 0), 10016 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| Expert-written | 107 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Grammar replace / TRIM fixed-size | 107 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Refine only (model-irrelevant) | 107 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Keep, refined from expert-written | 107 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| No derived nodes (restricted language) | 107 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Grounded | 214 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |

# Q2 Compactness: abstract states on the same audited ground states

| operator | Expert-written | FORGE (invented) | Grammar replace / TRIM fixed | Refine only (model-irr.) | Grounded |
|---|---|---|---|---|---|
| Box World pick_key(K), 2 boxes | 478 | 1124 | 1867 | 3043 | 1829 |
| Box World unlock(L), 2 boxes | 236 | 605 | 1084 | 1916 | 1208 |
| Box World pick_key(K), 3 boxes | 772 | 1353 | 2060 | -- | -- |
| Box World unlock(L), 3 boxes | 469 | 860 | 1394 | -- | -- |
| Taxi pickup(P), 3 passengers | 220 | -- | 231 | 1320 | 330 |
| Taxi pickup(P), FORGE invented predicate, 3 passengers | 220 | -- | 231 | -- | -- |
| Taxi pickup(P), FORGE invented predicate, 4 passengers | 220 | -- | 228 | -- | -- |
| Taxi drop(P), 3 passengers | 220 | -- | 220 | 220 | 495 |
| Box World, Refine+Drop audit, 2 boxes, pick_key(K) | 478 | -- | 1867 | 3043 | -- |
| Box World, Refine+Drop audit, 2 boxes, unlock(L) | 236 | -- | 164 | 1916 | -- |
| Box World, Refine+Drop audit, 3 boxes, pick_key(K) | 772 | -- | 2060 | 2706 | -- |
| Box World, Refine+Drop audit, 3 boxes, unlock(L) | 469 | -- | 186 | 2096 | -- |
| Office pickup(X) | 213 | -- | 213 | 213 | 213 |
| Office deliver(X) | 107 | -- | 107 | 107 | 214 |

# Q3 Sample efficiency

## Tabular Q-learning

**Taxi**

| abstraction | seeds | budget | final (last 5 evals) | last eval | steps to 0.9 |
|---|---|---|---|---|---|
| FORGE: invented wrong_pickup_here (Haiku r5) | 5 | 500k, 3 pass. | 1.00 ± 0.00 | 1.00 ± 0.00 | 120k (5/5) |
| Grammar replace (∃ waiting passenger bit) | 5 | 500k, 3 pass. | 1.00 ± 0.00 | 1.00 ± 0.00 | 120k (5/5) |
| Expert-written | 5 | 500k, 3 pass. | 1.00 ± 0.00 | 1.00 ± 0.00 | 120k (5/5) |
| Refine+Drop (at(P), at(taxi)) | 5 | 500k, 3 pass. | 1.00 ± 0.00 | 1.00 ± 0.00 | 120k (5/5) |
| Refine only (model-irrelevant) | 5 | 500k, 3 pass. | 0.03 ± 0.03 | 0.02 ± 0.03 | -- (0/5) |
| Grounded | 5 | 500k, 3 pass. | 1.00 ± 0.00 | 1.00 ± 0.00 | 300k (5/5) |
| No abstraction | 5 | 500k, 3 pass. | 0.00 ± 0.00 | 0.00 ± 0.00 | -- (0/5) |
| FORGE tabular (fallback = Discard), 2 passengers | 2 | 500k, 2 pass. | 1.00 ± 0.00 | 1.00 ± 0.00 | 120k (2/2) |

**Office World**

| abstraction | seeds | budget | final (last 5 evals) | last eval | steps to 0.9 |
|---|---|---|---|---|---|
| FORGE (already fixed-size) | 5 | 200k | 1.00 ± 0.00 | 1.00 ± 0.00 | 60k (5/5) |
| Expert-written | 5 | 200k | 1.00 ± 0.00 | 1.00 ± 0.00 | 60k (5/5) |
| Grounded | 5 | 200k | 1.00 ± 0.00 | 1.00 ± 0.00 | 60k (5/5) |
| No abstraction | 5 | 200k | 0.43 ± 0.11 | 0.59 ± 0.07 | -- (0/5) |

**Box World** (3M runs are FORGE-era, 500k runs are Dec 13; different budgets, do not mix in one plot without saying so)

| abstraction | seeds | budget | final (last 5 evals) | last eval | steps to 0.9 |
|---|---|---|---|---|---|
| FORGE: invented predicates (Haiku) | 5 | 3M | 0.87 ± 0.05 | 0.83 ± 0.13 | 240k (5/5) |
| Offset + sensors (hand-written; same partition) | 4 | 3M | 0.88 ± 0.05 | 0.84 ± 0.14 | 270k (4/4) |
| Grammar replace = Discard at(Lock) (TRIM fixed) | 5 | 3M | 0.86 ± 0.03 | 0.83 ± 0.10 | 600k (5/5) |
| Expert-written | 5 | 3M | 0.69 ± 0.04 | 0.66 ± 0.14 | 1.80M (5/5) |
| Grounded | 5 | 3M | 0.88 ± 0.02 | 0.86 ± 0.08 | 220k (5/5) |
| No abstraction | 5 | 3M | 0.44 ± 0.02 | 0.45 ± 0.12 | -- (0/5) |
| No derived nodes (restricted language) | 2 | 3M | 0.83 ± 0.05 | 0.88 ± 0.04 | 130k (2/2) |
| Refine only (model-irrelevant) | 5 | 3M | 0.44 ± 0.02 | 0.45 ± 0.12 | -- (0/5) |
| Grammar replace = Discard at(Lock) (TRIM fixed) | 5 | 500k | 0.76 ± 0.05 | 0.79 ± 0.08 | 210k (2/5) |
| Expert-written | 5 | 500k | 0.51 ± 0.11 | 0.42 ± 0.21 | -- (0/5) |
| Refine only (model-irrelevant) | 5 | 500k | 0.26 ± 0.04 | 0.26 ± 0.04 | -- (0/5) |
| Grounded | 5 | 500k | 0.83 ± 0.02 | 0.85 ± 0.05 | 220k (5/5) |
| No abstraction | 5 | 500k | 0.32 ± 0.05 | 0.35 ± 0.12 | -- (0/5) |

![](figures/q3_tabular_taxi_office.png)

![](figures/q3_tabular_boxworld.png)

## DQN

**Box World** (FORGE/offset use `--dqn-relative`; dqn4 lines use `--dqn-coords --dqn-vocab`: encodings differ)

| abstraction | seeds | budget | final (last 5 evals) | last eval | steps to 0.9 |
|---|---|---|---|---|---|
| FORGE: invented predicates (--dqn-relative) | 2 | 500k | 0.99 ± 0.01 | 1.00 ± 0.00 | 80k (2/2) |
| Offset + sensors (--dqn-relative) | 2 | 500k | 0.98 ± 0.00 | 1.00 ± 0.00 | 80k (2/2) |
| Grammar replace / TRIM fixed (dqn4) | 5 | 500k | 0.99 ± 0.01 | 0.99 ± 0.02 | 80k (5/5) |
| Expert-written (dqn4) | 5 | 500k | 0.81 ± 0.05 | 0.84 ± 0.07 | 60k (5/5) |
| No derived nodes (dqn4) | 5 | 500k | 0.62 ± 0.06 | 0.58 ± 0.08 | 140k (3/5) |
| Grounded (dqn4) | 5 | 500k | 0.50 ± 0.04 | 0.53 ± 0.14 | 90k (2/5) |
| No abstraction (dqn4) | 5 | 500k | 0.97 ± 0.02 | 0.99 ± 0.02 | 180k (5/5) |

**Taxi** (dqn5: static wall atoms out of the input for every abstraction)

| abstraction | seeds | budget | final (last 5 evals) | last eval | steps to 0.9 |
|---|---|---|---|---|---|
| Grammar replace (∃ bit) (dqn5) | 5 | 500k, 3 pass. | 1.00 ± 0.00 | 1.00 ± 0.00 | 100k (5/5) |
| Expert-written (dqn5) | 5 | 500k, 3 pass. | 1.00 ± 0.01 | 1.00 ± 0.00 | 100k (5/5) |
| Discard = FORGE fallback (dqn5) | 5 | 500k, 3 pass. | 0.98 ± 0.04 | 0.93 ± 0.16 | 100k (5/5) |
| Grounded (dqn5) | 5 | 500k, 3 pass. | 0.98 ± 0.05 | 1.00 ± 0.00 | 120k (5/5) |
| No abstraction (dqn5) | 5 | 500k, 3 pass. | 0.00 ± 0.00 | 0.00 ± 0.00 | -- (0/5) |
| FORGE DQN (fallback = Discard), 2 passengers | 2 | 500k, 2 pass. | 1.00 ± 0.00 | 1.00 ± 0.00 | 100k (2/2) |

![](figures/q3_dqn.png)

# Q4 Generalization

## Zero-shot

| abstraction (DQN, trained on 2 boxes) | seeds | final on 2 | zero-shot on 3 |
|---|---|---|---|
| FORGE: invented predicates (--dqn-relative) | 2 | 0.99 ± 0.01 | 0.98 ± 0.03 |
| Offset + sensors (--dqn-relative) | 2 | 0.98 ± 0.00 | 0.95 ± 0.04 |
| Grammar replace / TRIM fixed (dqn4) | 5 | 0.99 ± 0.01 | 0.98 ± 0.01 |
| Expert-written (dqn4) | 5 | 0.81 ± 0.05 | 0.64 ± 0.07 |
| No derived nodes (dqn4) | 5 | 0.62 ± 0.06 | 0.44 ± 0.09 |
| Grounded (dqn4) | 5 | 0.50 ± 0.04 | 0.00 ± 0.01 |
| No abstraction (dqn4) | 5 | 0.97 ± 0.02 | 0.10 ± 0.04 |

| abstraction (DQN, trained on 3 passengers) | seeds | final on 3 | zero-shot on 4 |
|---|---|---|---|
| Grammar replace (∃ bit) (dqn5) | 5 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| Expert-written (dqn5) | 5 | 1.00 ± 0.01 | 0.98 ± 0.04 |
| Discard = FORGE fallback (dqn5) | 5 | 0.98 ± 0.04 | 0.95 ± 0.09 |
| Grounded (dqn5) | 5 | 0.98 ± 0.05 | 0.01 ± 0.01 |
| No abstraction (dqn5) | 5 | 0.00 ± 0.00 | 0.00 ± 0.00 |

| abstraction (trained on 2 passengers) | seeds | final on 2 | zero-shot on 3 | zero-shot on 4 |
|---|---|---|---|---|
| FORGE tabular (fallback = Discard), 2 passengers | 2 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| FORGE DQN (fallback = Discard), 2 passengers | 2 | 1.00 ± 0.00 | 0.91 ± 0.13 | 0.87 ± 0.18 |

| abstraction (tabular, trained on 3 passengers) | seeds | final on 3 | zero-shot on 4 |
|---|---|---|---|
| FORGE: invented wrong_pickup_here (Haiku r5) | 5 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| Grammar replace (∃ waiting passenger bit) | 5 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| Expert-written | 5 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| Refine+Drop (at(P), at(taxi)) | 5 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| Refine only (model-irrelevant) | 5 | 0.03 ± 0.03 | 0.31 ± 0.06 |
| Grounded | 5 | 1.00 ± 0.00 | 0.27 ± 0.08 |
| No abstraction | 5 | 0.00 ± 0.00 | 0.00 ± 0.01 |

| abstraction (tabular, 500k on 2 boxes) | seeds | final on 2 | zero-shot on 3 |
|---|---|---|---|
| Grammar replace / TRIM fixed | 5 | 0.76 ± 0.05 | 0.48 ± 0.04 |
| Expert-written | 5 | 0.51 ± 0.11 | 0.42 ± 0.22 |
| No abstraction | 5 | 0.32 ± 0.05 | 0.05 ± 0.02 |

## Train on the larger task: warm start vs scratch

**DQN, Box World 2 → 3 boxes (300k on 3)**

| abstraction | seeds warm/scratch | warm: first eval on target | warm: final | scratch: final | warm: steps to 0.9 | scratch: steps to 0.9 |
|---|---|---|---|---|---|---|
| FORGE (invented, --dqn-relative) | 2/2 | 0.97 ± 0.04 | 0.99 ± 0.01 | 1.00 ± 0.00 | 0k | 100k |
| Offset + sensors (--dqn-relative) | 1/1 | 0.90 | 0.99 | 0.99 | 0k | 80k |
| Grammar replace / TRIM fixed (dqn4) | 5/5 | 1.00 ± 0.00 | 0.98 ± 0.01 | 0.98 ± 0.02 | 0k | 120k |
| Expert-written (dqn4) | 5/5 | 0.63 ± 0.04 | 0.61 ± 0.06 | 0.55 ± 0.07 | 150k | 170k |
| No derived nodes (dqn4) | 5/5 | 0.40 ± 0.09 | 0.25 ± 0.06 | 0.31 ± 0.05 | -- | 120k |
| No abstraction (dqn4) | 5/5 | 0.12 ± 0.08 | 0.96 ± 0.02 | 0.37 ± 0.08 | 60k | -- |
| Grounded (dqn4) | 5/0 | 0.02 ± 0.04 | 0.03 ± 0.02 | -- | -- | -- |

![](figures/q4_dqn_warm_scratch.png)

**Tabular, Box World 2 → 3 boxes**

| abstraction | seeds warm/scratch | warm: first eval on target | warm: final | scratch: final | warm: steps to 0.9 | scratch: steps to 0.9 |
|---|---|---|---|---|---|---|
| FORGE / offset (seed 0) | 1/1 | 0.80 | 0.70 | 0.90 | 2.02M | 720k |
| FORGE, optimistic warm start (seed 0) | 1/1 | 0.80 | 0.76 | 0.90 | 200k | 720k |
| FORGE, longer exploration warm (seed 0) | 1/1 | 0.80 | 0.80 | 0.90 | 840k | 720k |
| Grammar replace / TRIM fixed (seed 0) | 1/1 | 0.75 | 0.59 | 0.75 | -- | 1.48M |
| No derived nodes (seed 0) | 1/1 | 0.65 | 0.71 | 0.74 | 420k | 2.44M |
| Keep (seed 0) | 1/1 | 0.20 | 0.25 | 0.24 | -- | -- |
| TRIM fixed, 500k→300k | 5/5 | 0.50 ± 0.05 | 0.48 ± 0.04 | 0.44 ± 0.05 | -- | -- |
| Expert-written, 500k→300k | 5/5 | 0.34 ± 0.27 | 0.16 ± 0.04 | 0.14 ± 0.03 | -- | -- |
| No derived nodes, 500k→300k | 5/5 | 0.71 ± 0.07 | 0.65 ± 0.02 | 0.60 ± 0.04 | 60k | -- |
| No abstraction, 500k→300k | 5/5 | 0.03 ± 0.07 | 0.04 ± 0.01 | 0.07 ± 0.03 | -- | -- |

![](figures/q4_taxi_2to4.png)

# What is missing (as of this commit)

**Q1 Safety**
- Box World 3-box audit has no Keep / Grounded / Discard-unlock rows; Taxi and Office audits are from TRIM-era names (FORGE Taxi = Discard row, same as D-FOCI's partition).
- Audits are seed-0 layouts only. `forge/audits/offset_2boxes` is a truncated 397k-state audit with odd counts: not used.
- Unlock Discard state (at(agent), neighbor(Dir,L)) has no audit row and no runs.

**Q2 Compactness**
- No abstract-state-space size as a function of #objects (formula column); only counts on audited states.
- Keep at 3 boxes not audited, so its growth is not shown empirically.

**Q3 Sample efficiency**
- FORGE Box World: 2 seeds tabular (Haiku), 2 seeds DQN. Offset (same partition) has 4 tabular / 2 DQN; need 5 seeds of the FORGE state.
- Box World DQN: FORGE uses `--dqn-relative`, every baseline (dqn4) uses `--dqn-coords --dqn-vocab`. Rerun baselines with `--dqn-relative`, or FORGE with the dqn4 encoding.
- Box World tabular: FORGE-era runs are 3M; D-FOCI / Grounded / No abstraction only 500k. Need all lines at one budget, 5 seeds.
- Taxi: FORGE now passes (Haiku r5 wrong_pickup_here, 5 tabular seeds); FORGE DQN with this state not run yet.
- Grounded at 500k tabular Box World (0.83) beats TRIM fixed at 500k (0.76): needs a sentence or the 3M comparison.
- No CDL learning curves (only held-out conflict rate, results/largo/cdl).

**Q4 Generalization**
- Taxi only to 4 passengers (4 depots). 8-10 needs free-cell sampling + retraining.
- Box World only 2 -> 3 boxes.
- FORGE Box World warm/scratch: DQN 2 seeds; tabular 1 seed, and tabular warm start (0.70-0.80) is below scratch (0.90).
- FORGE Taxi DQN zero-shot 2 -> 3/4: 0.91 / 0.87 (2 seeds) vs tabular 1.00.
- No zero-shot for Keep in Box World (by construction it grows) and no Grounded scratch-on-3 DQN runs.

**Not in any question yet**
- Office moving-office shift (results/largo/shift), start network only (results/largo/learn/*_start_only), CraftWorld (dqn6, ego_2m).
