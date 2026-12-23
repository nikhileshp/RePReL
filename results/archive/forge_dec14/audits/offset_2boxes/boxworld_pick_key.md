# Exact Q* audit, boxworld pick_key

2000 start states from planner episodes (seed 0), 397912 reachable ground states audited (truncated), Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap |
|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 21 | 11 | 290420 (73.0%) | 0.412 | 0.2207 | 90.8% | 10.791 |
| TRIM fixed-size | 263512 | 3 | 15 (0.0%) | 0.404 | 0.0000 | 44.2% | 10.379 |
| TRIM model-irrelevant | 31 | 15 | 226144 (56.8%) | 0.412 | 0.1503 | 82.8% | 10.791 |
