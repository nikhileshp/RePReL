# Exact Q* audit, office deliver

614 start states from planner episodes (seed 0), 10016 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap | mean Q* deviation | max Q* gap / reward range | policy value loss max | policy value loss mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 107 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 | 0.0000 | 0.000 | 0.000 | 0.0000 |
| grounded | 214 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0.0% | 0.000 | 0.0000 | 0.000 | 0.000 | 0.0000 |
