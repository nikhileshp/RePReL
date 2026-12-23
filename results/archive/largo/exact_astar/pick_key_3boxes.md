# Exact a*-check, Box World pick_key, 3 boxes

511 start layouts from planner episodes (seed 0), 15369 reachable ground states, true Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost over ground states | abstract states whose members differ in Q* | ground states whose abstract state never occurs in 2-box data |
|---|---|---|---|---|---|---|---|
| fixed-size (ours) | 6069 | 1 | 2 (0.0%) | 0.197 | 0.0000 | 206 | 38.9% |
| model-irrelevant set (ours) | 15133 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0 | 98.5% |
| hand D-FOCI | 1625 | 65 | 2360 (15.4%) | 0.400 | 0.0303 | 769 | 33.2% |
