# Exact Q* audit, boxworld pick_key

1213 start states from planner episodes (seed 0), 3043 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap | mean Q* deviation | max Q* gap / reward range | policy value loss max | policy value loss mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 478 | 11 | 82 (2.7%) | 0.400 | 0.0052 | 76.1% | 1.392 | 0.1734 | 0.127 | 20.279 | 0.9480 |
| TRIM fixed-size | 1615 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 7.7% | 0.783 | 0.0124 | 0.071 | 0.000 | 0.0000 |
| grounded | 1829 | 58 | 173 (5.7%) | 0.203 | 0.0042 | 33.9% | 0.994 | 0.0428 | 0.090 | 20.279 | 0.9469 |
