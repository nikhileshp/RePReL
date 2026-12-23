| abstraction | seeds | budget | final (last 5 evals) | last eval | steps to 0.9 |
|---|---|---|---|---|---|
| Grammar replace (∃ bit) (dqn5) | 5 | 500k, 3 pass. | 1.00 ± 0.00 | 1.00 ± 0.00 | 100k (5/5) |
| Expert-written (dqn5) | 5 | 500k, 3 pass. | 1.00 ± 0.01 | 1.00 ± 0.00 | 100k (5/5) |
| Discard = FORGE fallback (dqn5) | 5 | 500k, 3 pass. | 0.98 ± 0.04 | 0.93 ± 0.16 | 100k (5/5) |
| Grounded (dqn5) | 5 | 500k, 3 pass. | 0.98 ± 0.05 | 1.00 ± 0.00 | 120k (5/5) |
| No abstraction (dqn5) | 5 | 500k, 3 pass. | 0.00 ± 0.00 | 0.00 ± 0.00 | -- (0/5) |
| FORGE DQN (fallback = Discard), 2 passengers | 2 | 500k, 2 pass. | 1.00 ± 0.00 | 1.00 ± 0.00 | 100k (2/2) |
