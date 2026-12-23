Share of 200 starts from which the operator finishes within twice the fewest steps. Zero-shot: no learning on the new map. Few-shot: after 50k Q-learning steps there, from the training values (warm) or from nothing (cold). 5 seeds; Haiku: mean of its runs, each with 5 seeds. Unsafe: abstract states whose members share no optimal abstract action.

## minigrid: pickup (1,664 training states)

| Test maps | Abstraction | States (unsafe) | Zero-shot | Unseen | Few-shot warm | Few-shot cold |
|---|---|---|---|---|---|---|
| 3 extra keys | D2L k=5 (approximate, 39.5% left out) | 4 (3) | 0.26 | 0.00 | 0.89 | 0.86 |
| 3 extra keys | Fixed rule list (no LLM) | 443 (43) | 0.45 | 0.46 | 0.96 | 0.93 |
| 3 extra keys | Refine only | 1,396 (0) | 0.00 | 1.00 | 1.00 | 1.00 |
| 3 extra keys | Initialize only | 11 (11) | 0.00 | 0.64 | 0.02 | 0.01 |
| 3 extra keys | No abstraction | 1,664 (0) | 0.00 | 1.00 | 1.00 | 1.00 |
| 3 extra keys | Random actions |  | 0.04 | 0.00 |  |  |
| 3 extra keys | D2L k=5 (greedy) | 3 (2) | 0.23 | 0.00 | 0.40 | 0.39 |
| 16x16 | D2L k=5 (approximate, 39.5% left out) | 4 (3) | 0.05 | 0.00 | 0.12 | 0.14 |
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
| 3 extra keys | Fixed rule list (no LLM) | 440 (35) | 0.28 | 0.68 | 0.91 | 0.99 |
| 3 extra keys | Refine only | 1,648 (0) | 0.00 | 1.00 | 1.00 | 1.00 |
| 3 extra keys | Initialize only | 19 (19) | 0.00 | 1.00 | 0.00 | 0.00 |
| 3 extra keys | No abstraction | 1,744 (0) | 0.00 | 1.00 | 1.00 | 1.00 |
| 3 extra keys | Random actions |  | 0.01 | 0.00 |  |  |
| 3 extra keys | D2L k=5 (greedy) | 1 (1) | 0.01 | 0.00 | 0.00 | 0.01 |
| 16x16 | D2L k=5 (approximate, 36.2% left out) | 7 (6) | 0.03 | 0.00 | 0.04 | 0.03 |
| 16x16 | Fixed rule list (no LLM) | 440 (35) | 0.80 | 0.00 | 0.24 | 0.39 |
| 16x16 | Refine only | 1,648 (0) | 0.00 | 1.00 | 0.03 | 0.03 |
| 16x16 | Initialize only | 19 (19) | 0.00 | 0.00 | 0.00 | 0.00 |
| 16x16 | No abstraction | 1,744 (0) | 0.00 | 1.00 | 0.03 | 0.03 |
| 16x16 | Random actions |  | 0.00 | 0.00 |  |  |
| 16x16 | D2L k=5 (greedy) | 1 (1) | 0.00 | 0.00 | 0.00 | 0.00 |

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
