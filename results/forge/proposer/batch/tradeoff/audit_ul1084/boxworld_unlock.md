# Exact Q* audit, boxworld unlock

1049 start states from planner episodes (seed 0), 1916 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap |
|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 236 | 14 | 525 (27.4%) | 0.404 | 0.0324 | 76.1% | 1.406 | 0.1849 |
| TRIM fixed-size | 1084 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 4.3% | 0.799 | 0.0091 |
