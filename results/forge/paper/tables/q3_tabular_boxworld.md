| abstraction | seeds | budget | final (last 5 evals) | last eval | steps to 0.9 |
|---|---|---|---|---|---|
| FORGE: invented predicates (Haiku) | 2 | 3M | 0.85 ± 0.03 | 0.73 ± 0.11 | 310k (2/2) |
| Offset + sensors (hand-written; same partition) | 4 | 3M | 0.88 ± 0.05 | 0.84 ± 0.14 | 270k (4/4) |
| Grammar replace = Discard at(Lock) (TRIM fixed) | 2 | 3M | 0.85 ± 0.04 | 0.80 ± 0.07 | 380k (2/2) |
| No derived nodes (restricted language) | 2 | 3M | 0.83 ± 0.05 | 0.88 ± 0.04 | 130k (2/2) |
| Keep (model-irrelevant) | 4 | 3M | 0.44 ± 0.02 | 0.48 ± 0.12 | -- (0/4) |
| Grammar replace = Discard at(Lock) (TRIM fixed) | 5 | 500k | 0.76 ± 0.05 | 0.79 ± 0.08 | 210k (2/5) |
| D-FOCI (expert) | 5 | 500k | 0.51 ± 0.11 | 0.42 ± 0.21 | -- (0/5) |
| Keep (model-irrelevant) | 5 | 500k | 0.26 ± 0.04 | 0.26 ± 0.04 | -- (0/5) |
| Grounded | 5 | 500k | 0.83 ± 0.02 | 0.85 ± 0.05 | 220k (5/5) |
| No abstraction | 5 | 500k | 0.32 ± 0.05 | 0.35 ± 0.12 | -- (0/5) |
