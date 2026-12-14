| abstraction | seeds warm/scratch | warm: first eval on target | warm: final | scratch: final | warm: steps to 0.9 | scratch: steps to 0.9 |
|---|---|---|---|---|---|---|
| FORGE (invented, --dqn-relative) | 2/2 | 0.97 ± 0.04 | 0.99 ± 0.01 | 1.00 ± 0.00 | 0k | 100k |
| Offset + sensors (--dqn-relative) | 1/1 | 0.90 | 0.99 | 0.99 | 0k | 80k |
| Grammar replace / TRIM fixed (dqn4) | 5/5 | 1.00 ± 0.00 | 0.98 ± 0.01 | 0.98 ± 0.02 | 0k | 120k |
| Expert-written (dqn4) | 5/5 | 0.63 ± 0.04 | 0.61 ± 0.06 | 0.55 ± 0.07 | 150k | 170k |
| No derived nodes (dqn4) | 5/5 | 0.40 ± 0.09 | 0.25 ± 0.06 | 0.31 ± 0.05 | -- | 120k |
| No abstraction (dqn4) | 5/5 | 0.12 ± 0.08 | 0.96 ± 0.02 | 0.37 ± 0.08 | 60k | -- |
| Grounded (dqn4) | 5/0 | 0.02 ± 0.04 | 0.03 ± 0.02 | -- | -- | -- |
