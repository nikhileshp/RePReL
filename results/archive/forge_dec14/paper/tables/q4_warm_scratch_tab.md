| abstraction | seeds warm/scratch | warm: first eval on target | warm: final | scratch: final | warm: steps to 0.9 | scratch: steps to 0.9 |
|---|---|---|---|---|---|---|
| FORGE / offset (seed 0) | 1/1 | 0.80 | 0.70 | 0.90 | 2.02M | 720k |
| FORGE, optimistic warm start (seed 0) | 1/1 | 0.80 | 0.76 | 0.90 | 200k | 720k |
| FORGE, longer exploration warm (seed 0) | 1/1 | 0.80 | 0.80 | 0.90 | 840k | 720k |
| Grammar replace / TRIM fixed (seed 0) | 1/1 | 0.75 | 0.59 | 0.75 | -- | 1.48M |
| No derived nodes (seed 0) | 1/1 | 0.65 | 0.71 | 0.74 | 420k | 2.44M |
| Keep (seed 0) | 1/1 | 0.20 | 0.25 | 0.24 | -- | -- |
| TRIM fixed, 500k→300k | 5/5 | 0.50 ± 0.05 | 0.48 ± 0.04 | 0.44 ± 0.05 | -- | -- |
| Expert-written, 500k→300k | 5/5 | 0.34 ± 0.27 | 0.16 ± 0.04 | 0.14 ± 0.03 | -- | -- |
| No derived nodes, 500k→300k | 5/5 | 0.71 ± 0.07 | 0.65 ± 0.02 | 0.60 ± 0.04 | 60k | -- |
| No abstraction, 500k→300k | 5/5 | 0.03 ± 0.07 | 0.04 ± 0.01 | 0.07 ± 0.03 | -- | -- |
