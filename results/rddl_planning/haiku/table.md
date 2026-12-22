# Haiku runs: 5 per operator, 3 rounds x 4 candidates

Selected = the proposer loop's own order (planning_propose.history): 0 unsafe with the fewest
abstract states, else the smallest share of training states in unsafe abstract states.

## put_on (blocksworld): 1/5 runs reach 0 unsafe

| run | selected | states | unsafe | safe candidates | blocks6 success / optimal length (unseen) | flag |
|---|---|---|---|---|---|---|
| 0 | r3c3 | 42 | 5 | 0/12 | 0.90 / 0.86 (0.03) |  |
| 1 | r2c0 | 84 | 1 | 0/12 | 0.82 / 0.81 (0.18) |  |
| 2 | r3c2 | 24 | 7 | 0/12 | 1.00 / 0.23 (0.00) |  |
| 3 | r2c0 | 47 | 14 | 0/12 | 0.98 / 0.87 (0.02) |  |
| 4 | r2c0 | 75 | 0 | 2/12 | 0.86 / 0.86 (0.14) |  |
| mean | | | | | 0.91 / 0.73 (0.07) | |
| no LLM (rules) | | 54 | 0 | | 0.83 / 0.80 (0.17) | |

## move_disk (hanoi): 3/5 runs reach 0 unsafe

| run | selected | states | unsafe | safe candidates | disks6 success / optimal length (unseen) | disks7 success / optimal length (unseen) | flag |
|---|---|---|---|---|---|---|---|
| 0 | r2c0 | 21 | 19 | 0/12 | 0.60 / 0.60 (0.01) | 0.52 / 0.52 (0.04) |  |
| 1 | r2c0 | 121 | 0 | 5/12 | 0.83 / 0.83 (0.17) | 0.71 / 0.71 (0.29) | layout |
| 2 | r3c0 | 4 | 0 | 5/12 | 0.84 / 0.84 (0.00) | 0.86 / 0.86 (0.00) | solver+disk |
| 3 | r2c1 | 31 | 0 | 2/12 | 0.95 / 0.95 (0.02) | 0.86 / 0.86 (0.12) | solver |
| 4 | r2c1 | 67 | 27 | 0/12 | 0.82 / 0.82 (0.00) | 0.70 / 0.70 (0.00) |  |
| mean | | | | | 0.81 / 0.81 (0.04) | 0.73 / 0.73 (0.09) | |
| no LLM (rules) | | 88 | 36 | | 0.50 / 0.40 (0.11) | 0.43 / 0.35 (0.23) | |

Flagged candidates (states, unsafe): run1 r2c0 layout (121, 0); run1 r2c1 layout (121, 0); run1 r2c2 layout (121, 0); run1 r3c0 layout (121, 0); run1 r3c1 layout (121, 0); run1 r2c3 layout (47, 27); run2 r3c0 solver+disk (4, 0); run2 r3c1 solver+disk (10, 0); run2 r3c2 solver+disk (19, 0); run2 r2c0 solver (31, 0); run2 r3c3 solver+disk (31, 0); run2 r2c1 solver (23, 22); run2 r2c2 solver (11, 10); run2 r2c3 solver (5, 4); run3 r2c1 solver (31, 0); run3 r3c0 solver (31, 0); run3 r2c0 solver (23, 8); run3 r3c1 solver (15, 8); run3 r2c2 solver (11, 4); run3 r3c2 solver (7, 4); run3 r3c3 solver (3, 2)

## clear (blocksworld): 5/5 runs reach 0 unsafe

| run | selected | states | unsafe | safe candidates | blocks6 success / optimal length (unseen) | flag |
|---|---|---|---|---|---|---|
| 0 | r1c0 | 2 | 0 | 11/12 | 1.00 / 1.00 (0.00) |  |
| 1 | r3c0 | 2 | 0 | 11/12 | 1.00 / 1.00 (0.00) |  |
| 2 | r2c0 | 2 | 0 | 8/12 | 1.00 / 1.00 (0.00) |  |
| 3 | r2c0 | 4 | 0 | 5/12 | 1.00 / 1.00 (0.00) |  |
| 4 | r3c0 | 2 | 0 | 6/12 | 1.00 / 1.00 (0.00) |  |
| mean | | | | | 1.00 / 1.00 (0.00) | |
| no LLM (rules) | | 2 | 0 | | 1.00 / 1.00 (0.00) | |

## load (logistics): 5/5 runs reach 0 unsafe

| run | selected | states | unsafe | safe candidates | c4b3 success / optimal length (unseen) | c6b4 success / optimal length (unseen) | flag |
|---|---|---|---|---|---|---|---|
| 0 | r2c0 | 5 | 0 | 12/12 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| 1 | r3c0 | 5 | 0 | 11/12 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| 2 | r1c0 | 5 | 0 | 11/12 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| 3 | r1c0 | 8 | 0 | 9/12 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| 4 | r1c0 | 5 | 0 | 12/12 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| mean | | | | | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) | |
| no LLM (rules) | | 8 | 0 | | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) | |

## deliver (logistics): 5/5 runs reach 0 unsafe

| run | selected | states | unsafe | safe candidates | c4b3 success / optimal length (unseen) | c6b4 success / optimal length (unseen) | flag |
|---|---|---|---|---|---|---|---|
| 0 | r1c0 | 4 | 0 | 12/12 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| 1 | r1c0 | 4 | 0 | 12/12 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| 2 | r1c0 | 4 | 0 | 12/12 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| 3 | r1c0 | 4 | 0 | 10/12 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| 4 | r1c0 | 4 | 0 | 10/12 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| mean | | | | | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) | |
| no LLM (rules) | | 4 | 0 | | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) | |

