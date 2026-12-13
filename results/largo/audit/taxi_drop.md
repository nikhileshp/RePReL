# Exact Q* audit, taxi drop

391 start states from planner episodes (seed 0), 550 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap |
|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 220 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| TRIM fixed-size | 220 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| TRIM model-irrelevant | 220 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| TRIM from D-FOCI | 220 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| lifted, no relational nodes | 220 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
| grounded | 495 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
