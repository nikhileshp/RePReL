# Exact Q* audit, boxworld pick_key

999 start states from planner episodes (seed 0), 2706 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap |
|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 772 | 16 | 58 (2.1%) | 0.400 | 0.0045 | 67.2% | 1.406 |
| TRIM fixed-size | 2060 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 2.3% | 0.404 |
| TRIM model-irrelevant | 2706 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 |
