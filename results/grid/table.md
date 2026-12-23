Share of 200 starts from which the operator finishes within twice the fewest steps. Zero-shot: no learning on the new map. Few-shot: after 50k Q-learning steps there, from the training values (warm) or from nothing (cold). 5 seeds; Haiku: mean of its runs, each with 5 seeds. Unsafe: abstract states whose members share no optimal abstract action.

## minigrid: pickup (1,664 training states)

| Test maps | Abstraction | States (unsafe) | Zero-shot | Unseen | Few-shot warm | Few-shot cold |
|---|---|---|---|---|---|---|
| 3 extra keys | D2L k=5 (approximate, 39.5% left out) | 4 (3) | 0.26 | 0.00 | 0.89 | 0.86 |
| 3 extra keys | GRL (5 seeds) | | 0.24 | | 0.97 | |
| 3 extra keys | Fixed rule list (no LLM) | 443 (43) | 0.45 | 0.46 | 0.96 | 0.93 |
| 3 extra keys | Refine only | 1,396 (0) | 0.00 | 1.00 | 1.00 | 1.00 |
| 3 extra keys | Initialize only | 11 (11) | 0.00 | 0.64 | 0.02 | 0.01 |
| 3 extra keys | No abstraction | 1,664 (0) | 0.00 | 1.00 | 1.00 | 1.00 |
| 3 extra keys | Random actions |  | 0.04 | 0.00 |  |  |
| 3 extra keys | D2L k=5 (greedy) | 3 (2) | 0.23 | 0.00 | 0.40 | 0.39 |
| 16x16 | D2L k=5 (approximate, 39.5% left out) | 4 (3) | 0.05 | 0.00 | 0.12 | 0.14 |
| 16x16 | GRL (5 seeds) | | 0.06 | | 0.45 | |
| 16x16 | Fixed rule list (no LLM) | 443 (43) | 0.15 | 0.04 | 0.15 | 0.16 |
| 16x16 | Refine only | 1,396 (0) | 0.00 | 1.00 | 0.06 | 0.06 |
| 16x16 | Initialize only | 11 (11) | 0.00 | 1.00 | 0.00 | 0.00 |
| 16x16 | No abstraction | 1,664 (0) | 0.00 | 1.00 | 0.07 | 0.07 |
| 16x16 | Random actions |  | 0.01 | 0.00 |  |  |
| 16x16 | D2L k=5 (greedy) | 3 (2) | 0.05 | 0.00 | 0.16 | 0.15 |

## minigrid: unlock (1,792 training states)

| Test maps | Abstraction | States (unsafe) | Zero-shot | Unseen | Few-shot warm | Few-shot cold |
|---|---|---|---|---|---|---|
| 3 extra keys | D2L k=5 (approximate, 36.2% left out) | 7 (6) | 0.10 | 0.00 | 0.41 | 0.50 |
| 3 extra keys | GRL (5 seeds) | | 0.23 | | 1.00 | |
| 3 extra keys | Fixed rule list (no LLM) | 440 (35) | 0.28 | 0.68 | 0.91 | 0.99 |
| 3 extra keys | Refine only | 1,648 (0) | 0.00 | 1.00 | 1.00 | 1.00 |
| 3 extra keys | Initialize only | 19 (19) | 0.00 | 1.00 | 0.00 | 0.00 |
| 3 extra keys | No abstraction | 1,744 (0) | 0.00 | 1.00 | 1.00 | 1.00 |
| 3 extra keys | Random actions |  | 0.01 | 0.00 |  |  |
| 3 extra keys | D2L k=5 (greedy) | 1 (1) | 0.01 | 0.00 | 0.00 | 0.01 |
| 16x16 | D2L k=5 (approximate, 36.2% left out) | 7 (6) | 0.03 | 0.00 | 0.04 | 0.03 |
| 16x16 | GRL (5 seeds) | | 0.00 | | 0.26 | |
| 16x16 | Fixed rule list (no LLM) | 440 (35) | 0.80 | 0.00 | 0.24 | 0.39 |
| 16x16 | Refine only | 1,648 (0) | 0.00 | 1.00 | 0.03 | 0.03 |
| 16x16 | Initialize only | 19 (19) | 0.00 | 0.00 | 0.00 | 0.00 |
| 16x16 | No abstraction | 1,744 (0) | 0.00 | 1.00 | 0.03 | 0.03 |
| 16x16 | Random actions |  | 0.00 | 0.00 |  |  |
| 16x16 | D2L k=5 (greedy) | 1 (1) | 0.00 | 0.00 | 0.00 | 0.00 |

## minigrid: reach (23,056 training states)

| Test maps | Abstraction | States (unsafe) | Zero-shot | Unseen | Few-shot warm | Few-shot cold |
|---|---|---|---|---|---|---|
| 3 extra keys | D2L k=5 (approximate, 34.7% left out) | 56 (49) | 0.00 | 0.00 | 0.00 | 0.00 |
| 3 extra keys | Fixed rule list (no LLM) | 583 (45) | 0.00 | 1.00 | 0.00 | 0.00 |
| 3 extra keys | Refine only | 12,628 (143) | 0.10 | 0.90 | 0.11 | 0.00 |
| 3 extra keys | Initialize only | 3 (3) | 0.00 | 0.00 | 0.00 | 0.00 |
| 3 extra keys | No abstraction | 23,056 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| 3 extra keys | Random actions |  | 0.00 | 0.00 |  |  |
| 3 extra keys | D2L k=5 (greedy) | 12 (12) | 0.00 | 0.00 | 0.00 | 0.00 |
| 16x16 | D2L k=5 (approximate, 34.7% left out) | 56 (49) | 0.00 | 0.00 | 0.00 | 0.00 |
| 16x16 | Fixed rule list (no LLM) | 583 (45) | 0.34 | 0.66 | 0.00 | 0.00 |
| 16x16 | Refine only | 12,628 (143) | 0.00 | 1.00 | 0.00 | 0.00 |
| 16x16 | Initialize only | 3 (3) | 0.00 | 1.00 | 0.00 | 0.00 |
| 16x16 | No abstraction | 23,056 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| 16x16 | Random actions |  | 0.00 | 0.00 |  |  |
| 16x16 | D2L k=5 (greedy) | 12 (12) | 0.00 | 0.00 | 0.00 | 0.00 |

## dungeon: get_key_in_door (6,099 training states)

| Test maps | Abstraction | States (unsafe) | Zero-shot | Unseen | Few-shot warm | Few-shot cold |
|---|---|---|---|---|---|---|
| large room | D2L k=5 (approximate, 1.0% left out) | 1,745 (896) | 0.00 | 1.00 | 0.01 | 0.01 |
| large room | Fixed rule list (no LLM) | 351 (3) | 0.00 | 0.98 | 0.00 | 0.00 |
| large room | Refine only | 3,104 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| large room | Initialize only | 9 (9) | 0.00 | 0.00 | 0.00 | 0.00 |
| large room | No abstraction | 5,907 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| large room | Random actions |  | 0.00 | 0.00 |  |  |
| large room | D2L k=5 (greedy) | 369 (218) | 0.00 | 0.60 | 0.00 | 0.01 |
| 3 enemies | D2L k=5 (approximate, 1.0% left out) | 1,745 (896) | 0.00 | 0.81 | 0.01 | 0.01 |
| 3 enemies | Fixed rule list (no LLM) | 351 (3) | 0.00 | 0.95 | 0.00 | 0.00 |
| 3 enemies | Refine only | 3,104 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| 3 enemies | Initialize only | 9 (9) | 0.00 | 0.00 | 0.00 | 0.00 |
| 3 enemies | No abstraction | 5,907 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| 3 enemies | Random actions |  | 0.00 | 0.00 |  |  |
| 3 enemies | D2L k=5 (greedy) | 369 (218) | 0.00 | 0.63 | 0.03 | 0.01 |

## office: pickup (17,659 training states)

| Test maps | Abstraction | States (unsafe) | Zero-shot | Unseen | Few-shot warm | Few-shot cold |
|---|---|---|---|---|---|---|
| new places | D2L k=5 (approximate, 47.0% left out) | 229 (84) | 0.03 | 0.47 | 0.11 | 0.10 |
| new places | Fixed rule list (no LLM) | 510 (68) | 0.04 | 0.61 | 0.08 | 0.06 |
| new places | Refine only | 1,280 (0) | 0.14 | 0.85 | 0.29 | 0.14 |
| new places | Initialize only | 1,280 (0) | 0.14 | 0.85 | 0.29 | 0.14 |
| new places | Expert-written | 1,280 (0) | 0.14 | 0.85 | 0.29 | 0.14 |
| new places | No abstraction | 17,659 (0) | 0.00 | 1.00 | 0.12 | 0.12 |
| new places | Random actions |  | 0.03 | 0.00 |  |  |
| new places | D2L k=5 (greedy) | 30 (12) | 0.10 | 0.00 | 0.02 | 0.03 |
| 6 items | D2L k=5 (approximate, 47.0% left out) | 229 (84) | 0.04 | 0.04 | 0.05 | 0.09 |
| 6 items | Fixed rule list (no LLM) | 510 (68) | 0.01 | 0.76 | 0.03 | 0.03 |
| 6 items | Refine only | 1,280 (0) | 0.01 | 0.99 | 0.10 | 0.10 |
| 6 items | Initialize only | 1,280 (0) | 0.01 | 0.99 | 0.10 | 0.10 |
| 6 items | Expert-written | 1,280 (0) | 0.01 | 0.99 | 0.10 | 0.10 |
| 6 items | No abstraction | 17,659 (0) | 0.00 | 1.00 | 0.06 | 0.06 |
| 6 items | Random actions |  | 0.04 | 0.00 |  |  |
| 6 items | D2L k=5 (greedy) | 30 (12) | 0.04 | 0.00 | 0.01 | 0.02 |

## office: deliver (3,361 training states)

| Test maps | Abstraction | States (unsafe) | Zero-shot | Unseen | Few-shot warm | Few-shot cold |
|---|---|---|---|---|---|---|
| new places | D2L k=5 (approximate, 27.1% left out) | 117 (50) | 0.00 | 0.56 | 0.09 | 0.08 |
| new places | Fixed rule list (no LLM) | 153 (18) | 0.04 | 0.29 | 0.06 | 0.06 |
| new places | Refine only | 428 (0) | 0.00 | 1.00 | 0.32 | 0.32 |
| new places | Initialize only | 428 (0) | 0.00 | 1.00 | 0.32 | 0.32 |
| new places | Expert-written | 428 (0) | 0.00 | 1.00 | 0.32 | 0.32 |
| new places | No abstraction | 3,361 (0) | 0.00 | 1.00 | 0.17 | 0.17 |
| new places | Random actions |  | 0.04 | 0.00 |  |  |
| new places | D2L k=5 (greedy) | 100 (22) | 0.03 | 0.53 | 0.03 | 0.04 |
| 6 items | D2L k=5 (approximate, 27.1% left out) | 117 (50) | 0.05 | 0.05 | 0.06 | 0.06 |
| 6 items | Fixed rule list (no LLM) | 153 (18) | 0.14 | 0.53 | 0.05 | 0.06 |
| 6 items | Refine only | 428 (0) | 0.28 | 0.72 | 0.59 | 0.32 |
| 6 items | Initialize only | 428 (0) | 0.28 | 0.72 | 0.59 | 0.32 |
| 6 items | Expert-written | 428 (0) | 0.28 | 0.72 | 0.59 | 0.32 |
| 6 items | No abstraction | 3,361 (0) | 0.00 | 1.00 | 0.12 | 0.12 |
| 6 items | Random actions |  | 0.02 | 0.00 |  |  |
| 6 items | D2L k=5 (greedy) | 100 (22) | 0.03 | 0.00 | 0.02 | 0.03 |
