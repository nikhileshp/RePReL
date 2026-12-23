# Exact Q* audit, taxi pickup

782 start states from planner episodes (seed 0), 2420 reachable ground states audited, Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost | ground states in abstract states whose members differ in Q* | max Q* gap | mean Q* deviation | max Q* gap / reward range | policy value loss max | policy value loss mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D-FOCI (expert) | 220 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 4.3% | 20.385 | 0.2227 | 0.927 | 0.000 | 0.0000 |
