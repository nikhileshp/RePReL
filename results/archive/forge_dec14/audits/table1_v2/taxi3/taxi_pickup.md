# Exact Q* audit, taxi pickup

633 start states from planner episodes (seed 0), 1485 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap | mean Q* deviation | max Q* gap / reward range | policy value loss max | policy value loss mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 220 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 5.1% | 20.385 | 0.4144 | 0.927 | 0.000 | 0.0000 |
| grounded | 330 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 4.4% | 20.385 | 0.3689 | 0.927 | 0.000 | 0.0000 |
