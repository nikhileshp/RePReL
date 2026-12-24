Success on the whole task of Blocksworld and Logistics, also on instances too large to
enumerate: the planner picks the operator, each operator acts with its own abstraction.

Share of 100 problems done within twice the plan's steps, mean of five seeds (Ours: also of five proposal runs, the runs in brackets).

## blocks6: 5.2 operators, 15 steps on average, 36 at most

| Method | Zero-shot | Unseen | Few-shot, 10k | Few-shot, 50k |
|---|---|---|---|---|
| Ours | 0.72 (0.75 0.83 0.41 0.90 0.72) | 0.05 (0.00 0.09 0.00 0.00 0.16) | 0.65 (0.89 0.79 0.09 0.70 0.81) | 0.73 (0.90 0.85 0.13 0.91 0.87) |
| PDDL + refine + prune | 0.00 | 1.00 | 0.03 | 0.07 |
| D2L MaxSAT, K=5 | 0.85 | 0.00 | 0.88 | 0.88 |
| D2L MaxSAT, K=9 | 0.79 | 0.00 | 0.57 | 0.75 |
| No abstraction, with operators | 0.00 | 1.00 | 0.00 | 0.00 |
| No abstraction, no operators |  |  | 0.00 | 0.00 |
| Random actions | 0.00 | 0.00 |  |  |
| Every operator in its fewest steps, ties at random | 0.89 | 0.00 |  |  |

## blocks7: 6.2 operators, 18 steps on average, 44 at most

| Method | Zero-shot | Unseen | Few-shot, 10k | Few-shot, 50k |
|---|---|---|---|---|
| Ours | 0.60 (0.53 0.79 0.25 0.88 0.54) | 0.09 (0.00 0.12 0.00 0.00 0.32) | 0.54 (0.73 0.64 0.06 0.69 0.58) | 0.69 (0.89 0.82 0.08 0.85 0.80) |
| PDDL + refine + prune | 0.00 | 1.00 | 0.00 | 0.01 |
| D2L MaxSAT, K=5 | 0.80 | 0.00 | 0.59 | 0.84 |
| D2L MaxSAT, K=9 | 0.61 | 0.00 | 0.66 | 0.75 |
| No abstraction, with operators | 0.00 | 1.00 | 0.00 | 0.00 |
| No abstraction, no operators |  |  | 0.00 | 0.00 |
| Random actions | 0.00 | 0.00 |  |  |
| Every operator in its fewest steps, ties at random | 0.85 | 0.00 |  |  |

## blocks10: 9.6 operators, 29 steps on average, 50 at most

| Method | Zero-shot | Unseen | Few-shot, 10k | Few-shot, 50k |
|---|---|---|---|---|
| Ours | 0.45 (0.48 0.62 0.03 0.82 0.31) | 0.18 (0.00 0.31 0.00 0.00 0.59) | 0.50 (0.48 0.79 0.02 0.52 0.69) | 0.59 (0.70 0.77 0.00 0.72 0.74) |
| PDDL + refine + prune | 0.00 | 1.00 | 0.00 | 0.00 |
| D2L MaxSAT, K=5 | 0.73 | 0.00 | 0.52 | 0.77 |
| D2L MaxSAT, K=9 | 0.46 | 0.00 | 0.57 | 0.63 |
| No abstraction, with operators | 0.00 | 1.00 | 0.00 | 0.00 |
| No abstraction, no operators |  |  | 0.00 | 0.00 |
| Random actions | 0.00 | 0.00 |  |  |
| Every operator in its fewest steps, ties at random | 0.75 | 0.00 |  |  |

## blocks20: 22.6 operators, 69 steps on average, 138 at most

| Method | Zero-shot | Unseen | Few-shot, 10k | Few-shot, 50k |
|---|---|---|---|---|
| Ours | 0.25 (0.15 0.35 0.00 0.70 0.04) | 0.30 (0.00 0.60 0.00 0.00 0.92) | 0.25 (0.17 0.46 0.00 0.26 0.37) | 0.50 (0.68 0.59 0.00 0.73 0.51) |
| PDDL + refine + prune | 0.00 | 1.00 | 0.00 | 0.00 |
| D2L MaxSAT, K=5 | 0.47 | 0.00 | 0.27 | 0.48 |
| D2L MaxSAT, K=9 | 0.10 | 0.00 | 0.37 | 0.59 |
| No abstraction, with operators | 0.00 | 1.00 | 0.00 | 0.00 |
| No abstraction, no operators |  |  | 0.00 | 0.00 |
| Random actions | 0.00 | 0.00 |  |  |
| Every operator in its fewest steps, ties at random | 0.32 | 0.00 |  |  |

## c4b3: 4.4 operators, 16 steps on average, 23 at most

| Method | Zero-shot | Unseen | Few-shot, 10k | Few-shot, 50k |
|---|---|---|---|---|
| Ours | 1.00 (1.00 1.00 1.00 1.00 1.00) | 0.00 (0.00 0.00 0.00 0.00 0.00) | 1.00 (1.00 1.00 1.00 1.00 1.00) | 1.00 (1.00 1.00 1.00 1.00 1.00) |
| PDDL + refine + prune | 0.24 | 0.76 | 1.00 | 1.00 |
| D2L MaxSAT, K=9 | 1.00 | 0.00 | 1.00 | 1.00 |
| No abstraction, with operators | 0.00 | 1.00 | 0.01 | 0.51 |
| No abstraction, no operators |  |  | 0.00 | 0.01 |
| Random actions | 0.00 | 0.00 |  |  |
| Every operator in its fewest steps, ties at random | 1.00 | 0.00 |  |  |

## c6b4: 6.7 operators, 25 steps on average, 31 at most

| Method | Zero-shot | Unseen | Few-shot, 10k | Few-shot, 50k |
|---|---|---|---|---|
| Ours | 1.00 (1.00 1.00 1.00 1.00 1.00) | 0.00 (0.00 0.00 0.00 0.00 0.00) | 1.00 (1.00 1.00 1.00 1.00 1.00) | 1.00 (1.00 1.00 1.00 1.00 1.00) |
| PDDL + refine + prune | 0.00 | 1.00 | 1.00 | 1.00 |
| D2L MaxSAT, K=9 | 1.00 | 0.00 | 1.00 | 1.00 |
| No abstraction, with operators | 0.00 | 1.00 | 0.00 | 0.00 |
| No abstraction, no operators |  |  | 0.00 | 0.00 |
| Random actions | 0.00 | 0.00 |  |  |
| Every operator in its fewest steps, ties at random | 1.00 | 0.00 |  |  |

## c10b8: 14.4 operators, 55 steps on average, 63 at most

| Method | Zero-shot | Unseen | Few-shot, 10k | Few-shot, 50k |
|---|---|---|---|---|
| Ours | 1.00 (1.00 1.00 1.00 1.00 1.00) | 0.00 (0.00 0.00 0.00 0.00 0.00) | 1.00 (1.00 1.00 1.00 1.00 1.00) | 1.00 (1.00 1.00 1.00 1.00 1.00) |
| PDDL + refine + prune | 0.00 | 1.00 | 0.00 | 0.97 |
| D2L MaxSAT, K=9 | 1.00 | 0.00 | 1.00 | 1.00 |
| No abstraction, with operators | 0.00 | 1.00 | 0.00 | 0.00 |
| No abstraction, no operators |  |  | 0.00 | 0.00 |
| Random actions | 0.00 | 0.00 |  |  |
| Every operator in its fewest steps, ties at random | 1.00 | 0.00 |  |  |
