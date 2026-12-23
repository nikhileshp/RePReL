# Exact Q* audit, boxworld pick_key

1213 start states from planner episodes (seed 0), 3043 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap |
|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 478 | 11 | 82 (2.7%) | 0.400 | 0.0052 | 76.1% | 1.392 |
| TRIM fixed-size | 1867 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 3.3% | 0.404 |
| TRIM model-irrelevant | 3043 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| TRIM from D-FOCI | 3043 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| lifted, no relational nodes | 1127 | 65 | 285 (9.4%) | 0.203 | 0.0050 | 52.1% | 0.994 |
| grounded | 1829 | 58 | 173 (5.7%) | 0.203 | 0.0042 | 33.9% | 0.994 |
