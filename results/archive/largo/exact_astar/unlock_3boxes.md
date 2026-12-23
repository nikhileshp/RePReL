# Exact a*-check, Box World unlock, 3 boxes

376 start layouts from planner episodes (seed 0), 11570 reachable ground states, true Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost over ground states | abstract states whose members differ in Q* | ground states whose abstract state never occurs in 2-box data |
|---|---|---|---|---|---|---|---|
| fixed-size (ours) | 3804 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 117 | 29.9% |
| model-irrelevant set (ours) | 11570 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0 | 94.9% |
| hand D-FOCI | 852 | 49 | 2498 (21.6%) | 0.404 | 0.0287 | 384 | 31.1% |
