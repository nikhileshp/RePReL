# Exact Q* audit, boxworld unlock

1049 start states from planner episodes (seed 0), 1916 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap |
|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 236 | 14 | 525 (27.4%) | 0.404 | 0.0324 | 76.1% | 1.406 |
| TRIM fixed-size | 164 | 36 | 1612 (84.1%) | 0.412 | 0.1582 | 86.9% | 1.598 |
| TRIM model-irrelevant | 1916 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
