# Exact Q* audit, taxi pickup

633 start states from planner episodes (seed 0), 1485 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap |
|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 220 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 5.1% | 20.385 |
| TRIM fixed-size | 231 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| TRIM model-irrelevant | 1320 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| TRIM from D-FOCI | 1320 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| lifted, no relational nodes | 220 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 5.1% | 20.385 |
| grounded | 330 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 4.4% | 20.385 |
