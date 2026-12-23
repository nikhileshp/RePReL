| abstraction | seeds | budget | final (last 5 evals) | last eval | steps to 0.9 |
|---|---|---|---|---|---|
| FORGE: invented predicates (Haiku) | 5 | 3M | 0.87 ± 0.05 | 0.83 ± 0.13 | 240k (5/5) |
| Offset + sensors (hand-written; same partition) | 4 | 3M | 0.88 ± 0.05 | 0.84 ± 0.14 | 270k (4/4) |
| Grammar replace = Discard at(Lock) (TRIM fixed) | 5 | 3M | 0.86 ± 0.03 | 0.83 ± 0.10 | 600k (5/5) |
| Expert-written | 5 | 3M | 0.69 ± 0.04 | 0.66 ± 0.14 | 1.80M (5/5) |
| Grounded | 5 | 3M | 0.88 ± 0.02 | 0.86 ± 0.08 | 220k (5/5) |
| No abstraction | 5 | 3M | 0.44 ± 0.02 | 0.45 ± 0.12 | -- (0/5) |
| No derived nodes (restricted language) | 2 | 3M | 0.83 ± 0.05 | 0.88 ± 0.04 | 130k (2/2) |
| Refine only (model-irrelevant) | 5 | 3M | 0.44 ± 0.02 | 0.45 ± 0.12 | -- (0/5) |
| Grammar replace = Discard at(Lock) (TRIM fixed) | 5 | 500k | 0.76 ± 0.05 | 0.79 ± 0.08 | 210k (2/5) |
| Expert-written | 5 | 500k | 0.51 ± 0.11 | 0.42 ± 0.21 | -- (0/5) |
| Refine only (model-irrelevant) | 5 | 500k | 0.26 ± 0.04 | 0.26 ± 0.04 | -- (0/5) |
| Grounded | 5 | 500k | 0.83 ± 0.02 | 0.85 ± 0.05 | 220k (5/5) |
| No abstraction | 5 | 500k | 0.32 ± 0.05 | 0.35 ± 0.12 | -- (0/5) |
