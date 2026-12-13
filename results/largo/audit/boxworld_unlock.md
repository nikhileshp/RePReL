# Exact Q* audit, boxworld unlock

1049 start states from planner episodes (seed 0), 1916 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap |
|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 236 | 14 | 525 (27.4%) | 0.404 | 0.0324 | 76.1% | 1.406 |
| TRIM fixed-size | 1084 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 4.3% | 0.799 |
| TRIM model-irrelevant | 1916 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| TRIM from D-FOCI | 1916 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| lifted, no relational nodes | 808 | 23 | 91 (4.7%) | 0.201 | 0.0025 | 32.1% | 1.004 |
| grounded | 1208 | 23 | 72 (3.8%) | 0.201 | 0.0025 | 24.4% | 1.004 |
