# Exact Q* audit, boxworld pick_key

500 start states from planner episodes (seed 0), 1183 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap |
|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 315 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 67.2% | 1.199 |
| TRIM fixed-size | 756 | 8 | 24 (2.0%) | 0.199 | 0.0013 | 24.5% | 0.984 |
