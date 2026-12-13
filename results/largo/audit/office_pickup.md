# Exact Q* audit, office pickup

442 start states from planner episodes (seed 0), 13184 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap |
|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 213 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| TRIM fixed-size | 213 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| TRIM model-irrelevant | 213 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| TRIM from D-FOCI | 213 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| lifted, no relational nodes | 213 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| grounded | 213 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
