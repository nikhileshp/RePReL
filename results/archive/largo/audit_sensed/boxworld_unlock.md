# Exact Q* audit, boxworld unlock

500 start states from planner episodes (seed 0), 1008 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap |
|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 198 | 6 | 88 (8.7%) | 0.205 | 0.0174 | 71.7% | 1.392 |
| TRIM fixed-size | 767 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
