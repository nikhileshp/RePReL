# Exact Q* audit, boxworld unlock

1049 start states from planner episodes (seed 0), 1916 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap | mean Q* deviation | max Q* gap / reward range | policy value loss max | policy value loss mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 236 | 14 | 525 (27.4%) | 0.404 | 0.0324 | 76.1% | 1.406 | 0.1849 | 0.128 | 20.484 | 3.7589 |
| TRIM fixed-size | 635 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 5.8% | 0.799 | 0.0101 | 0.073 | 0.000 | 0.0000 |
| grounded | 1208 | 23 | 72 (3.8%) | 0.201 | 0.0025 | 24.4% | 1.004 | 0.0340 | 0.091 | 20.076 | 0.5758 |
