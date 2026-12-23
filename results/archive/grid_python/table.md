Share of 200 starts from which the operator finishes within twice the fewest steps. Zero-shot: no learning on the new map. Few-shot: after 50k Q-learning steps there, from the training values (warm) or from nothing (cold). 5 seeds; Haiku: mean of its runs, each with 5 seeds. Unsafe: abstract states whose members share no optimal abstract action.

## minigrid: pickup (1,664 training states)

| Test maps | Abstraction | States (unsafe) | Zero-shot | Unseen | Few-shot warm | Few-shot cold |
|---|---|---|---|---|---|---|
| 3 extra keys | Ours (Haiku, 5 runs) | 22 (6), 310 (11), 60 (5), 82 (5), 532 (3) | 0.84 | 0.14 | 0.99 | 0.99 |
| 3 extra keys | D2L k=9 | 1,307 (177) | 0.00 | 0.52 | 0.99 | 1.00 |
| 3 extra keys | D2L k=5 (approximate, 39.5% left out) | 4 (3) | 0.26 | 0.00 | 0.89 | 0.86 |
| 3 extra keys | GRL (5 seeds) | | 0.24 | | 0.97 | |
| 3 extra keys | Fixed rule list (no LLM) | 443 (43) | 0.45 | 0.46 | 0.96 | 0.93 |
| 3 extra keys | Refine only | 1,396 (0) | 0.00 | 1.00 | 1.00 | 1.00 |
| 3 extra keys | Initialize only | 11 (11) | 0.00 | 0.64 | 0.02 | 0.01 |
| 3 extra keys | No abstraction | 1,664 (0) | 0.00 | 1.00 | 1.00 | 1.00 |
| 3 extra keys | Random actions |  | 0.04 | 0.00 |  |  |
| 3 extra keys | D2L k=9 (greedy) | 463 (94) | 0.14 | 0.62 | 0.18 | 0.15 |
| 3 extra keys | D2L k=5 (greedy) | 3 (2) | 0.23 | 0.00 | 0.40 | 0.39 |
| 16x16 | Ours (Haiku, 5 runs) | 22 (6), 310 (11), 60 (5), 82 (5), 532 (3) | 0.86 | 0.14 | 0.94 | 0.85 |
| 16x16 | D2L k=9 | 1,307 (177) | 0.02 | 0.44 | 0.16 | 0.12 |
| 16x16 | D2L k=5 (approximate, 39.5% left out) | 4 (3) | 0.05 | 0.00 | 0.12 | 0.14 |
| 16x16 | GRL (5 seeds) | | 0.06 | | 0.45 | |
| 16x16 | Fixed rule list (no LLM) | 443 (43) | 0.15 | 0.04 | 0.15 | 0.16 |
| 16x16 | Refine only | 1,396 (0) | 0.00 | 1.00 | 0.06 | 0.06 |
| 16x16 | Initialize only | 11 (11) | 0.00 | 1.00 | 0.00 | 0.00 |
| 16x16 | No abstraction | 1,664 (0) | 0.00 | 1.00 | 0.07 | 0.07 |
| 16x16 | Random actions |  | 0.01 | 0.00 |  |  |
| 16x16 | D2L k=9 (greedy) | 463 (94) | 0.09 | 0.13 | 0.73 | 0.66 |
| 16x16 | D2L k=5 (greedy) | 3 (2) | 0.05 | 0.00 | 0.16 | 0.15 |

## minigrid: unlock (1,792 training states)

| Test maps | Abstraction | States (unsafe) | Zero-shot | Unseen | Few-shot warm | Few-shot cold |
|---|---|---|---|---|---|---|
| 3 extra keys | Ours (Haiku, 5 runs) | 144 (27), 107 (8), 132 (9), 138 (10), 58 (5) | 0.96 | 0.01 | 0.99 | 0.99 |
| 3 extra keys | D2L k=9 (approximate, 0.1% left out) | 594 (164) | 0.48 | 0.25 | 0.96 | 1.00 |
| 3 extra keys | D2L k=5 (approximate, 36.2% left out) | 7 (6) | 0.10 | 0.00 | 0.41 | 0.50 |
| 3 extra keys | GRL (5 seeds) | | 0.23 | | 1.00 | |
| 3 extra keys | Fixed rule list (no LLM) | 440 (35) | 0.28 | 0.68 | 0.91 | 0.99 |
| 3 extra keys | Refine only | 1,648 (0) | 0.00 | 1.00 | 1.00 | 1.00 |
| 3 extra keys | Initialize only | 19 (19) | 0.00 | 1.00 | 0.00 | 0.00 |
| 3 extra keys | No abstraction | 1,744 (0) | 0.00 | 1.00 | 1.00 | 1.00 |
| 3 extra keys | Random actions |  | 0.01 | 0.00 |  |  |
| 3 extra keys | D2L k=9 (greedy) | 4 (2) | 0.01 | 0.00 | 0.00 | 0.01 |
| 3 extra keys | D2L k=5 (greedy) | 1 (1) | 0.01 | 0.00 | 0.00 | 0.01 |
| 16x16 | Ours (Haiku, 5 runs) | 144 (27), 107 (8), 132 (9), 138 (10), 58 (5) | 1.00 | 0.00 | 0.95 | 1.00 |
| 16x16 | D2L k=9 (approximate, 0.1% left out) | 594 (164) | 0.52 | 0.07 | 0.65 | 0.80 |
| 16x16 | D2L k=5 (approximate, 36.2% left out) | 7 (6) | 0.03 | 0.00 | 0.04 | 0.03 |
| 16x16 | GRL (5 seeds) | | 0.00 | | 0.26 | |
| 16x16 | Fixed rule list (no LLM) | 440 (35) | 0.80 | 0.00 | 0.24 | 0.39 |
| 16x16 | Refine only | 1,648 (0) | 0.00 | 1.00 | 0.03 | 0.03 |
| 16x16 | Initialize only | 19 (19) | 0.00 | 0.00 | 0.00 | 0.00 |
| 16x16 | No abstraction | 1,744 (0) | 0.00 | 1.00 | 0.03 | 0.03 |
| 16x16 | Random actions |  | 0.00 | 0.00 |  |  |
| 16x16 | D2L k=9 (greedy) | 4 (2) | 0.00 | 0.00 | 0.00 | 0.00 |
| 16x16 | D2L k=5 (greedy) | 1 (1) | 0.00 | 0.00 | 0.00 | 0.00 |

## minigrid: reach (23,056 training states)

| Test maps | Abstraction | States (unsafe) | Zero-shot | Unseen | Few-shot warm | Few-shot cold |
|---|---|---|---|---|---|---|
| 3 extra keys | Ours (Haiku, 5 runs) | 320 (26), 62 (20), 164 (32), 163 (24), 1,240 (83) | 0.64 | 0.30 | 0.84 | 0.49 |
| 3 extra keys | D2L k=9 (approximate, 0.0% left out) | 7,392 (2738) | 0.00 | 1.00 | 0.00 | 0.00 |
| 3 extra keys | D2L k=5 (approximate, 34.7% left out) | 56 (49) | 0.00 | 0.00 | 0.00 | 0.00 |
| 3 extra keys | GRL (5 seeds) | | 0.00 | | 0.08 | |
| 3 extra keys | Fixed rule list (no LLM) | 583 (45) | 0.00 | 1.00 | 0.00 | 0.00 |
| 3 extra keys | Refine only | 22,964 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| 3 extra keys | Initialize only | 3 (3) | 0.00 | 0.00 | 0.00 | 0.00 |
| 3 extra keys | No abstraction | 23,056 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| 3 extra keys | Random actions |  | 0.00 | 0.00 |  |  |
| 3 extra keys | D2L k=9 (greedy) | 724 (190) | 0.00 | 0.89 | 0.40 | 0.04 |
| 3 extra keys | D2L k=5 (greedy) | 12 (12) | 0.00 | 0.00 | 0.00 | 0.00 |
| 16x16 | Ours (Haiku, 5 runs) | 320 (26), 62 (20), 164 (32), 163 (24), 1,240 (83) | 0.56 | 0.43 | 0.20 | 0.16 |
| 16x16 | D2L k=9 (approximate, 0.0% left out) | 7,392 (2738) | 0.00 | 0.72 | 0.00 | 0.00 |
| 16x16 | D2L k=5 (approximate, 34.7% left out) | 56 (49) | 0.00 | 0.00 | 0.00 | 0.00 |
| 16x16 | GRL (5 seeds) | | 0.00 | | 0.00 | |
| 16x16 | Fixed rule list (no LLM) | 583 (45) | 0.34 | 0.66 | 0.00 | 0.00 |
| 16x16 | Refine only | 22,964 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| 16x16 | Initialize only | 3 (3) | 0.00 | 1.00 | 0.00 | 0.00 |
| 16x16 | No abstraction | 23,056 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| 16x16 | Random actions |  | 0.00 | 0.00 |  |  |
| 16x16 | D2L k=9 (greedy) | 724 (190) | 0.00 | 0.72 | 0.00 | 0.00 |
| 16x16 | D2L k=5 (greedy) | 12 (12) | 0.00 | 0.00 | 0.00 | 0.00 |

## dungeon: attack_enemy (17,154 training states)

| Test maps | Abstraction | States (unsafe) | Zero-shot | Unseen | Few-shot warm | Few-shot cold |
|---|---|---|---|---|---|---|
| large room | Ours (Haiku, 5 runs) | 414 (58), 63 (15), 492 (67), 63 (45), 621 (53) | 0.23 | 0.60 | 0.87 | 0.62 |
| large room | D2L k=9 | 7,586 (2585) | 0.01 | 0.84 | 0.02 | 0.00 |
| large room | D2L k=5 (approximate, 0.7% left out) | 8,139 (4816) | 0.00 | 1.00 | 0.01 | 0.01 |
| large room | GRL (5 seeds) | | 0.00 | | 0.01 | |
| large room | Fixed rule list (no LLM) | 498 (27) | 0.01 | 0.75 | 0.01 | 0.01 |
| large room | Refine only | 15,122 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| large room | Initialize only | 11 (11) | 0.00 | 0.74 | 0.00 | 0.00 |
| large room | No abstraction | 17,154 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| large room | Random actions |  | 0.00 | 0.00 |  |  |
| large room | D2L k=9 (greedy) | 217 (55) | 0.00 | 0.54 | 0.06 | 0.13 |
| large room | D2L k=5 (greedy) | 604 (403) | 0.03 | 0.24 | 0.06 | 0.05 |
| 3 enemies | Ours (Haiku, 5 runs) | 414 (58), 63 (15), 492 (67), 63 (45), 621 (53) | 0.26 | 0.59 | 0.67 | 0.33 |
| 3 enemies | D2L k=9 | 7,586 (2585) | 0.01 | 0.71 | 0.01 | 0.01 |
| 3 enemies | D2L k=5 (approximate, 0.7% left out) | 8,139 (4816) | 0.00 | 1.00 | 0.00 | 0.00 |
| 3 enemies | GRL (5 seeds) | | 0.00 | | 0.00 | |
| 3 enemies | Fixed rule list (no LLM) | 498 (27) | 0.00 | 0.88 | 0.00 | 0.01 |
| 3 enemies | Refine only | 15,122 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| 3 enemies | Initialize only | 11 (11) | 0.00 | 0.89 | 0.00 | 0.00 |
| 3 enemies | No abstraction | 17,154 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| 3 enemies | Random actions |  | 0.00 | 0.00 |  |  |
| 3 enemies | D2L k=9 (greedy) | 217 (55) | 0.00 | 0.76 | 0.05 | 0.05 |
| 3 enemies | D2L k=5 (greedy) | 604 (403) | 0.05 | 0.54 | 0.04 | 0.01 |

## dungeon: get_key_in_door (6,099 training states)

| Test maps | Abstraction | States (unsafe) | Zero-shot | Unseen | Few-shot warm | Few-shot cold |
|---|---|---|---|---|---|---|
| large room | Ours (Haiku, 5 runs) | 170 (25), 172 (22), 153 (17), 292 (14), 237 (10) | 0.21 | 0.77 | 0.44 | 0.16 |
| large room | D2L k=9 | 1,210 (498) | 0.00 | 0.74 | 0.00 | 0.02 |
| large room | D2L k=5 (approximate, 1.0% left out) | 1,745 (896) | 0.00 | 1.00 | 0.01 | 0.01 |
| large room | GRL (5 seeds) | | 0.00 | | 0.02 | |
| large room | Fixed rule list (no LLM) | 351 (3) | 0.00 | 0.98 | 0.00 | 0.00 |
| large room | Refine only | 3,104 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| large room | Initialize only | 9 (9) | 0.00 | 0.00 | 0.00 | 0.00 |
| large room | No abstraction | 5,907 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| large room | Random actions |  | 0.00 | 0.00 |  |  |
| large room | D2L k=9 (greedy) | 323 (21) | 0.00 | 0.76 | 0.01 | 0.00 |
| large room | D2L k=5 (greedy) | 369 (218) | 0.00 | 0.60 | 0.00 | 0.01 |
| 3 enemies | Ours (Haiku, 5 runs) | 170 (25), 172 (22), 153 (17), 292 (14), 237 (10) | 0.12 | 0.84 | 0.55 | 0.27 |
| 3 enemies | D2L k=9 | 1,210 (498) | 0.00 | 0.93 | 0.01 | 0.01 |
| 3 enemies | D2L k=5 (approximate, 1.0% left out) | 1,745 (896) | 0.00 | 0.81 | 0.01 | 0.01 |
| 3 enemies | GRL (5 seeds) | | 0.00 | | 0.02 | |
| 3 enemies | Fixed rule list (no LLM) | 351 (3) | 0.00 | 0.95 | 0.00 | 0.00 |
| 3 enemies | Refine only | 3,104 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| 3 enemies | Initialize only | 9 (9) | 0.00 | 0.00 | 0.00 | 0.00 |
| 3 enemies | No abstraction | 5,907 (0) | 0.00 | 1.00 | 0.00 | 0.00 |
| 3 enemies | Random actions |  | 0.00 | 0.00 |  |  |
| 3 enemies | D2L k=9 (greedy) | 323 (21) | 0.00 | 0.74 | 0.00 | 0.00 |
| 3 enemies | D2L k=5 (greedy) | 369 (218) | 0.00 | 0.63 | 0.03 | 0.01 |

## office: pickup (17,659 training states)

| Test maps | Abstraction | States (unsafe) | Zero-shot | Unseen | Few-shot warm | Few-shot cold |
|---|---|---|---|---|---|---|
| new places | Ours (Haiku, 5 runs) | 312 (68), 867 (89), 142 (51), 90 (39), 179 (47) | 0.29 | 0.27 | 0.16 | 0.16 |
| new places | D2L k=9 (approximate, 3.9% left out) | 933 (435) | 0.01 | 0.60 | 0.14 | 0.13 |
| new places | D2L k=5 (approximate, 47.0% left out) | 229 (84) | 0.03 | 0.47 | 0.11 | 0.10 |
| new places | GRL (5 seeds) | | 0.04 | | 0.14 | |
| new places | Fixed rule list (no LLM) | 510 (68) | 0.04 | 0.61 | 0.08 | 0.06 |
| new places | Refine only | 1,280 (0) | 0.14 | 0.85 | 0.29 | 0.14 |
| new places | Initialize only | 1,280 (0) | 0.14 | 0.85 | 0.29 | 0.14 |
| new places | Expert-written | 1,280 (0) | 0.14 | 0.85 | 0.29 | 0.14 |
| new places | No abstraction | 17,659 (0) | 0.00 | 1.00 | 0.12 | 0.12 |
| new places | Random actions |  | 0.03 | 0.00 |  |  |
| new places | D2L k=9 (greedy) | 87 (34) | 0.05 | 0.00 | 0.03 | 0.03 |
| new places | D2L k=5 (greedy) | 30 (12) | 0.10 | 0.00 | 0.02 | 0.03 |
| 6 items | Ours (Haiku, 5 runs) | 312 (68), 867 (89), 142 (51), 90 (39), 179 (47) | 0.29 | 0.28 | 0.15 | 0.13 |
| 6 items | D2L k=9 (approximate, 3.9% left out) | 933 (435) | 0.00 | 0.66 | 0.07 | 0.08 |
| 6 items | D2L k=5 (approximate, 47.0% left out) | 229 (84) | 0.04 | 0.04 | 0.05 | 0.09 |
| 6 items | GRL (5 seeds) | | 0.04 | | 0.11 | |
| 6 items | Fixed rule list (no LLM) | 510 (68) | 0.01 | 0.76 | 0.03 | 0.03 |
| 6 items | Refine only | 1,280 (0) | 0.01 | 0.99 | 0.10 | 0.10 |
| 6 items | Initialize only | 1,280 (0) | 0.01 | 0.99 | 0.10 | 0.10 |
| 6 items | Expert-written | 1,280 (0) | 0.01 | 0.99 | 0.10 | 0.10 |
| 6 items | No abstraction | 17,659 (0) | 0.00 | 1.00 | 0.06 | 0.06 |
| 6 items | Random actions |  | 0.04 | 0.00 |  |  |
| 6 items | D2L k=9 (greedy) | 87 (34) | 0.03 | 0.00 | 0.02 | 0.02 |
| 6 items | D2L k=5 (greedy) | 30 (12) | 0.04 | 0.00 | 0.01 | 0.02 |

## office: deliver (3,361 training states)

| Test maps | Abstraction | States (unsafe) | Zero-shot | Unseen | Few-shot warm | Few-shot cold |
|---|---|---|---|---|---|---|
| new places | Ours (Haiku, 5 runs) | 172 (31), 109 (28), 109 (28), 191 (29), 93 (29) | 0.19 | 0.64 | 0.22 | 0.19 |
| new places | D2L k=9 (approximate, 1.4% left out) | 119 (67) | 0.00 | 0.12 | 0.18 | 0.21 |
| new places | D2L k=5 (approximate, 27.1% left out) | 117 (50) | 0.00 | 0.56 | 0.09 | 0.08 |
| new places | GRL (5 seeds) | | 0.07 | | 0.23 | |
| new places | Fixed rule list (no LLM) | 153 (18) | 0.04 | 0.29 | 0.06 | 0.06 |
| new places | Refine only | 428 (0) | 0.00 | 1.00 | 0.32 | 0.32 |
| new places | Initialize only | 428 (0) | 0.00 | 1.00 | 0.32 | 0.32 |
| new places | Expert-written | 428 (0) | 0.00 | 1.00 | 0.32 | 0.32 |
| new places | No abstraction | 3,361 (0) | 0.00 | 1.00 | 0.17 | 0.17 |
| new places | Random actions |  | 0.04 | 0.00 |  |  |
| new places | D2L k=9 (greedy) | 85 (12) | 0.00 | 0.27 | 0.06 | 0.06 |
| new places | D2L k=5 (greedy) | 100 (22) | 0.03 | 0.53 | 0.03 | 0.04 |
| 6 items | Ours (Haiku, 5 runs) | 172 (31), 109 (28), 109 (28), 191 (29), 93 (29) | 0.43 | 0.43 | 0.42 | 0.35 |
| 6 items | D2L k=9 (approximate, 1.4% left out) | 119 (67) | 0.10 | 0.24 | 0.28 | 0.33 |
| 6 items | D2L k=5 (approximate, 27.1% left out) | 117 (50) | 0.05 | 0.05 | 0.06 | 0.06 |
| 6 items | GRL (5 seeds) | | 0.06 | | 0.19 | |
| 6 items | Fixed rule list (no LLM) | 153 (18) | 0.14 | 0.53 | 0.05 | 0.06 |
| 6 items | Refine only | 428 (0) | 0.28 | 0.72 | 0.59 | 0.32 |
| 6 items | Initialize only | 428 (0) | 0.28 | 0.72 | 0.59 | 0.32 |
| 6 items | Expert-written | 428 (0) | 0.28 | 0.72 | 0.59 | 0.32 |
| 6 items | No abstraction | 3,361 (0) | 0.00 | 1.00 | 0.12 | 0.12 |
| 6 items | Random actions |  | 0.02 | 0.00 |  |  |
| 6 items | D2L k=9 (greedy) | 85 (12) | 0.07 | 0.01 | 0.06 | 0.07 |
| 6 items | D2L k=5 (greedy) | 100 (22) | 0.03 | 0.00 | 0.02 | 0.03 |

## craftworld: pick (26,343 training states)

| Test maps | Abstraction | States (unsafe) | Zero-shot | Unseen | Few-shot warm | Few-shot cold |
|---|---|---|---|---|---|---|
| 8x8 | Ours (Haiku, 5 runs) | 117 (8), 566 (2), 423 (2), 331 (15), 317 (3) | 0.28 | 0.68 | 0.89 | 0.91 |
| 8x8 | D2L k=9 | 4,108 (766) | 0.00 | 0.98 | 0.39 | 0.41 |
| 8x8 | D2L k=5 | 4,108 (766) | 0.00 | 0.98 | 0.39 | 0.41 |
| 8x8 | GRL (5 seeds) | | 0.02 | | 0.79 | |
| 8x8 | Fixed rule list (no LLM) | 1,886 (22) | 0.00 | 1.00 | 0.29 | 0.33 |
| 8x8 | Refine only | 17,105 (0) | 0.00 | 1.00 | 0.34 | 0.34 |
| 8x8 | Initialize only | 1 (1) | 0.00 | 0.00 | 0.01 | 0.01 |
| 8x8 | Expert-written | 859 (15) | 0.00 | 1.00 | 0.71 | 0.71 |
| 8x8 | No abstraction | 26,343 (0) | 0.00 | 1.00 | 0.37 | 0.37 |
| 8x8 | Random actions |  | 0.01 | 0.00 |  |  |
| 8x8 | D2L k=9 (greedy) | 295 (86) | 0.00 | 0.45 | 0.37 | 0.32 |
| 8x8 | D2L k=5 (greedy) | 166 (51) | 0.00 | 0.22 | 0.02 | 0.13 |
| 10x10 | Ours (Haiku, 5 runs) | 117 (8), 566 (2), 423 (2), 331 (15), 317 (3) | 0.26 | 0.71 | 0.75 | 0.70 |
| 10x10 | D2L k=9 | 4,108 (766) | 0.00 | 0.96 | 0.29 | 0.29 |
| 10x10 | D2L k=5 | 4,108 (766) | 0.00 | 0.96 | 0.29 | 0.29 |
| 10x10 | GRL (5 seeds) | | 0.01 | | 0.56 | |
| 10x10 | Fixed rule list (no LLM) | 1,886 (22) | 0.00 | 1.00 | 0.12 | 0.12 |
| 10x10 | Refine only | 17,105 (0) | 0.00 | 1.00 | 0.28 | 0.28 |
| 10x10 | Initialize only | 1 (1) | 0.00 | 0.00 | 0.00 | 0.00 |
| 10x10 | Expert-written | 859 (15) | 0.00 | 1.00 | 0.38 | 0.38 |
| 10x10 | No abstraction | 26,343 (0) | 0.00 | 1.00 | 0.28 | 0.28 |
| 10x10 | Random actions |  | 0.01 | 0.00 |  |  |
| 10x10 | D2L k=9 (greedy) | 295 (86) | 0.01 | 0.39 | 0.03 | 0.04 |
| 10x10 | D2L k=5 (greedy) | 166 (51) | 0.00 | 0.33 | 0.04 | 0.05 |

## craftworld: go_to (5,665 training states)

| Test maps | Abstraction | States (unsafe) | Zero-shot | Unseen | Few-shot warm | Few-shot cold |
|---|---|---|---|---|---|---|
| 8x8 | Ours (Haiku, 5 runs) | 156 (0), 61 (0), 61 (0), 76 (0), 84 (0) | 0.74 | 0.26 | 0.91 | 0.98 |
| 8x8 | D2L k=9 (approximate, 0.2% left out) | 529 (239) | 0.00 | 0.57 | 0.55 | 0.99 |
| 8x8 | D2L k=5 (approximate, 0.2% left out) | 569 (218) | 0.00 | 0.61 | 0.36 | 0.98 |
| 8x8 | GRL (5 seeds) | | 0.16 | | 0.94 | |
| 8x8 | Fixed rule list (no LLM) | 431 (0) | 0.00 | 0.99 | 0.70 | 0.90 |
| 8x8 | Refine only | 753 (0) | 0.00 | 1.00 | 1.00 | 1.00 |
| 8x8 | Initialize only | 12 (12) | 0.01 | 0.89 | 0.03 | 0.03 |
| 8x8 | Expert-written | 3,203 (0) | 0.00 | 1.00 | 0.99 | 0.99 |
| 8x8 | No abstraction | 5,665 (0) | 0.00 | 1.00 | 0.96 | 0.96 |
| 8x8 | Random actions |  | 0.03 | 0.00 |  |  |
| 8x8 | D2L k=9 (greedy) | 141 (47) | 0.14 | 0.25 | 0.66 | 0.62 |
| 8x8 | D2L k=5 (greedy) | 99 (40) | 0.12 | 0.14 | 0.34 | 0.37 |
| 10x10 | Ours (Haiku, 5 runs) | 156 (0), 61 (0), 61 (0), 76 (0), 84 (0) | 0.70 | 0.26 | 0.91 | 0.95 |
| 10x10 | D2L k=9 (approximate, 0.2% left out) | 529 (239) | 0.00 | 0.78 | 0.17 | 0.36 |
| 10x10 | D2L k=5 (approximate, 0.2% left out) | 569 (218) | 0.00 | 0.77 | 0.18 | 0.42 |
| 10x10 | GRL (5 seeds) | | 0.06 | | 0.28 | |
| 10x10 | Fixed rule list (no LLM) | 431 (0) | 0.00 | 1.00 | 0.49 | 0.67 |
| 10x10 | Refine only | 753 (0) | 0.00 | 1.00 | 0.49 | 0.49 |
| 10x10 | Initialize only | 12 (12) | 0.01 | 0.89 | 0.03 | 0.04 |
| 10x10 | Expert-written | 3,203 (0) | 0.00 | 1.00 | 0.46 | 0.46 |
| 10x10 | No abstraction | 5,665 (0) | 0.00 | 1.00 | 0.41 | 0.41 |
| 10x10 | Random actions |  | 0.01 | 0.00 |  |  |
| 10x10 | D2L k=9 (greedy) | 141 (47) | 0.21 | 0.39 | 0.16 | 0.22 |
| 10x10 | D2L k=5 (greedy) | 99 (40) | 0.10 | 0.10 | 0.21 | 0.21 |
