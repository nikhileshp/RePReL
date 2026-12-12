# Exact a*-check, Box World unlock

386 start layouts from planner episodes (seed 0), 12412 reachable ground states, true Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost over ground states | abstract states whose members differ in Q* |
|---|---|---|---|---|---|---|
| fixed-size (ours) | 3635 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 108 |
| model-irrelevant set (ours) | 12412 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0 |
| hand D-FOCI | 357 | 24 | 3539 (28.5%) | 0.404 | 0.0385 | 185 |
