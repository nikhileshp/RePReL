# Exact Q* audit, boxworld unlock

1035 start states from planner episodes (seed 0), 2096 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap | mean Q* deviation | max Q* gap / reward range | policy value loss max | policy value loss mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 469 | 11 | 246 (11.7%) | 0.404 | 0.0126 | 69.0% | 1.392 | 0.1593 | 0.127 | 20.484 | 2.1733 |
| TRIM fixed-size | 889 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 2.8% | 0.799 | 0.0053 | 0.073 | 0.000 | 0.0000 |
