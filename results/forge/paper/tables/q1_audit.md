**Box World pick_key(K), 2 boxes.** 1213 start states from planner episodes (seed 0), 3043 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| D-FOCI (expert) | 478 | 82 (2.7%) | 0.400 | 76.1% | 1.392 |
| Grammar replace / TRIM fixed-size | 1867 | 0 (0.0%) | 0.000 | 3.3% | 0.404 |
| Keep (model-irrelevant) | 3043 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Keep, refined from D-FOCI | 3043 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| No derived nodes (restricted language) | 1127 | 285 (9.4%) | 0.203 | 52.1% | 0.994 |
| Grounded | 1829 | 173 (5.7%) | 0.203 | 33.9% | 0.994 |
| FORGE: invented predicates (offset + sensors) | 1124 | 0 (0.0%) | 0.000 | 5.4% | 0.404 |
| offset + sensors + at(agent) | 1867 | 0 (0.0%) | 0.000 | 3.3% | 0.404 |

**Box World unlock(L), 2 boxes.** 1049 start states from planner episodes (seed 0), 1916 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| D-FOCI (expert) | 236 | 525 (27.4%) | 0.404 | 76.1% | 1.406 |
| Grammar replace / TRIM fixed-size | 1084 | 0 (0.0%) | 0.000 | 4.3% | 0.799 |
| Keep (model-irrelevant) | 1916 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Keep, refined from D-FOCI | 1916 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| No derived nodes (restricted language) | 808 | 91 (4.7%) | 0.201 | 32.1% | 1.004 |
| Grounded | 1208 | 72 (3.8%) | 0.201 | 24.4% | 1.004 |
| FORGE: invented predicates (offset + sensors) | 605 | 0 (0.0%) | 0.000 | 6.7% | 0.799 |
| offset + sensors + at(agent) | 1084 | 0 (0.0%) | 0.000 | 4.3% | 0.799 |

**Box World pick_key(K), 3 boxes.** 999 start states from planner episodes (seed 0), 2706 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| D-FOCI (expert) | 772 | 58 (2.1%) | 0.400 | 67.2% | 1.406 |
| Grammar replace / TRIM fixed-size | 2060 | 0 (0.0%) | 0.000 | 2.3% | 0.404 |
| FORGE: invented predicates (offset + sensors) | 1353 | 0 (0.0%) | 0.000 | 4.5% | 0.791 |
| offset + sensors + at(agent) | 2060 | 0 (0.0%) | 0.000 | 2.3% | 0.404 |

**Box World unlock(L), 3 boxes.** 1035 start states from planner episodes (seed 0), 2096 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| D-FOCI (expert) | 469 | 246 (11.7%) | 0.404 | 69.0% | 1.392 |
| Grammar replace / TRIM fixed-size | 1394 | 0 (0.0%) | 0.000 | 2.5% | 0.799 |
| FORGE: invented predicates (offset + sensors) | 860 | 0 (0.0%) | 0.000 | 4.0% | 0.799 |
| offset + sensors + at(agent) | 1394 | 0 (0.0%) | 0.000 | 2.5% | 0.799 |

**Taxi pickup(P), 3 passengers.** 633 start states from planner episodes (seed 0), 1485 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| D-FOCI (expert) | 220 | 0 (0.0%) | 0.000 | 5.1% | 20.385 |
| Grammar replace / TRIM fixed-size | 231 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Keep (model-irrelevant) | 1320 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Keep, refined from D-FOCI | 1320 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| No derived nodes (restricted language) | 220 | 0 (0.0%) | 0.000 | 5.1% | 20.385 |
| Grounded | 330 | 0 (0.0%) | 0.000 | 4.4% | 20.385 |

**Taxi drop(P), 3 passengers.** 391 start states from planner episodes (seed 0), 550 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| D-FOCI (expert) | 220 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Grammar replace / TRIM fixed-size | 220 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Keep (model-irrelevant) | 220 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Keep, refined from D-FOCI | 220 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| No derived nodes (restricted language) | 220 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Grounded | 495 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |

**Office pickup(X).** 442 start states from planner episodes (seed 0), 13184 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| D-FOCI (expert) | 213 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Grammar replace / TRIM fixed-size | 213 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Keep (model-irrelevant) | 213 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Keep, refined from D-FOCI | 213 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| No derived nodes (restricted language) | 213 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Grounded | 213 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |

**Office deliver(X).** 614 start states from planner episodes (seed 0), 10016 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | ground states losing the optimal action | max value lost | ground states with Q* differing | max Q* gap |
|---|---|---|---|---|---|
| D-FOCI (expert) | 107 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Grammar replace / TRIM fixed-size | 107 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Keep (model-irrelevant) | 107 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Keep, refined from D-FOCI | 107 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| No derived nodes (restricted language) | 107 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
| Grounded | 214 | 0 (0.0%) | 0.000 | 0.0% | 0.000 |
