# Exact Q* audit, boxworld unlock

1035 start states from planner episodes (seed 0), 2096 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap |
|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 469 | 11 | 246 (11.7%) | 0.404 | 0.0126 | 69.0% | 1.392 |
| TRIM fixed-size | 1394 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 2.5% | 0.799 |
| offset + sensors | 860 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 4.0% | 0.799 |
| offset + sensors + at(agent) | 1394 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 2.5% | 0.799 |
