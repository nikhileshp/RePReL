# Exact Q* audit, boxworld pick_key

999 start states from planner episodes (seed 0), 2706 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap | mean Q* deviation | max Q* gap / reward range | policy value loss max | policy value loss mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 772 | 16 | 58 (2.1%) | 0.400 | 0.0045 | 67.2% | 1.406 | 0.1597 | 0.128 | 20.279 | 0.9764 |
| TRIM fixed-size | 1753 | 4 | 9 (0.3%) | 0.203 | 0.0007 | 6.8% | 0.799 | 0.0137 | 0.073 | 20.279 | 0.2196 |
