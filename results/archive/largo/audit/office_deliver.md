# Exact Q* audit, office deliver

614 start states from planner episodes (seed 0), 10016 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap |
|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 107 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| TRIM fixed-size | 107 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| TRIM model-irrelevant | 107 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| TRIM from D-FOCI | 107 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| lifted, no relational nodes | 107 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| grounded | 214 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
