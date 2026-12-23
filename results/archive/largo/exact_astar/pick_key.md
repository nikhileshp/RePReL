# Exact a*-check, Box World pick_key

930 start layouts from planner episodes (seed 0), 29478 reachable ground states, true Q* by value iteration (gamma 0.99).

| abstraction | abstract states | with no common optimal action | ground states in them | max value lost | mean value lost over ground states | abstract states whose members differ in Q* |
|---|---|---|---|---|---|---|
| fixed-size (ours) | 6956 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 224 |
| model-irrelevant set (ours) | 28982 | 0 | 0 (0.0%) | 0.000 | 0.0000 | 0 |
| hand D-FOCI | 968 | 60 | 5927 (20.1%) | 0.400 | 0.0391 | 576 |
