# Haiku runs: 5 per operator and condition, 3 rounds x 4 candidates

Nick, Dec 22: "features should not solve problem". EXCLUDED lists the candidates whose code works
out the solution step by step, decided by reading the code: they walk the smaller disks from large
to small and switch the target rod after each misplaced disk (the recursion of the standard Hanoi
solution), two levels or more. Files are kept; selection skips them. Allowed: following a relation
(blocks above X), counts, and ONE_STEP, a single fixed step (where the largest misplaced smaller
disk is, and whether the disks below it in size are off its way). GROWS: the abstract state is not
of fixed size, it gets more values with more disks.

Selection per run, among the allowed candidates (planning_propose.history): 0 unsafe with the
fewest abstract states, else the smallest share of training states in unsafe abstract states.

## put_on (blocksworld), named: 1/5 runs with 0 unsafe

| run | selected | states | unsafe | safe / allowed / excluded | blocks6 success / optimal length (unseen) | flags |
|---|---|---|---|---|---|---|
| run0 | r3c3 | 42 | 5 | 0 / 12 / 0 | 0.90 / 0.86 (0.03) |  |
| run1 | r2c0 | 84 | 1 | 0 / 12 / 0 | 0.82 / 0.81 (0.18) |  |
| run2 | r3c2 | 24 | 7 | 0 / 12 / 0 | 1.00 / 0.23 (0.00) |  |
| run3 | r2c0 | 47 | 14 | 0 / 12 / 0 | 0.98 / 0.87 (0.02) |  |
| run4 | r2c0 | 75 | 0 | 2 / 12 / 0 | 0.86 / 0.86 (0.14) |  |
| mean | | | | | 0.91 / 0.73 (0.07) | |
| no LLM (rules) | | 54 | 0 | | 0.83 / 0.80 (0.17) | |

## put_on (blocksworld), disguised: 4/5 runs with 0 unsafe

| run | selected | states | unsafe | safe / allowed / excluded | blocks6 success / optimal length (unseen) | flags |
|---|---|---|---|---|---|---|
| c0 | r1c3 | 39 | 0 | 2 / 12 / 0 | 0.97 / 0.94 (0.03) |  |
| c1 | r2c0 | 39 | 0 | 2 / 12 / 0 | 0.95 / 0.95 (0.05) |  |
| c2 | r3c2 | 52 | 0 | 3 / 12 / 0 | 0.93 / 0.91 (0.07) |  |
| c3 | r1c2 | 31 | 2 | 0 / 10 / 0 | 0.92 / 0.89 (0.00) |  |
| c4 | r2c0 | 47 | 0 | 1 / 12 / 0 | 0.93 / 0.93 (0.07) |  |
| mean | | | | | 0.94 / 0.92 (0.04) | |
| no LLM (rules) | | 54 | 0 | | 0.83 / 0.80 (0.17) | |

## move_disk (hanoi), named: 1/5 runs with 0 unsafe

| run | selected | states | unsafe | safe / allowed / excluded | disks6 success / optimal length (unseen) | disks7 success / optimal length (unseen) | flags |
|---|---|---|---|---|---|---|---|
| run0 | r2c0 | 21 | 19 | 0 / 12 / 0 | 0.60 / 0.60 (0.01) | 0.52 / 0.52 (0.04) |  |
| run1 | r2c0 | 121 | 0 | 5 / 12 / 0 | 0.83 / 0.83 (0.17) | 0.71 / 0.71 (0.29) | not fixed-size |
| run2 | r1c3 | 17 | 13 | 0 / 5 / 7 | 0.49 / 0.49 (0.00) | 0.42 / 0.42 (0.00) |  |
| run3 | r2c3 | 5 | 2 | 0 / 6 / 6 | 0.58 / 0.58 (0.00) | 0.50 / 0.50 (0.00) | one-step check |
| run4 | r2c1 | 67 | 27 | 0 / 12 / 0 | 0.82 / 0.82 (0.00) | 0.70 / 0.70 (0.00) |  |
| mean | | | | | 0.66 / 0.66 (0.04) | 0.57 / 0.57 (0.06) | |
| no LLM (rules) | | 88 | 36 | | 0.50 / 0.40 (0.11) | 0.43 / 0.35 (0.23) | |

## move_disk (hanoi), named before the exclusion: 3/5 runs with 0 unsafe

| run | selected | states | unsafe | safe / allowed / excluded | disks6 success / optimal length (unseen) | disks7 success / optimal length (unseen) | flags |
|---|---|---|---|---|---|---|---|
| run0 | r2c0 | 21 | 19 | 0 / 12 / 0 | 0.60 / 0.60 (0.01) | 0.52 / 0.52 (0.04) |  |
| run1 | r2c0 | 121 | 0 | 5 / 12 / 0 | 0.83 / 0.83 (0.17) | 0.71 / 0.71 (0.29) | not fixed-size |
| run2 | r3c0 | 4 | 0 | 5 / 12 / 0 | 0.84 / 0.84 (0.00) | 0.86 / 0.86 (0.00) |  |
| run3 | r2c1 | 31 | 0 | 2 / 12 / 0 | 0.95 / 0.95 (0.02) | 0.86 / 0.86 (0.12) |  |
| run4 | r2c1 | 67 | 27 | 0 / 12 / 0 | 0.82 / 0.82 (0.00) | 0.70 / 0.70 (0.00) |  |
| mean | | | | | 0.81 / 0.81 (0.04) | 0.73 / 0.73 (0.09) | |
| no LLM (rules) | | 88 | 36 | | 0.50 / 0.40 (0.11) | 0.43 / 0.35 (0.23) | |

## move_disk (hanoi), named with one-step checks excluded too: 1/5 runs with 0 unsafe

| run | selected | states | unsafe | safe / allowed / excluded | disks6 success / optimal length (unseen) | disks7 success / optimal length (unseen) | flags |
|---|---|---|---|---|---|---|---|
| run0 | r2c0 | 21 | 19 | 0 / 12 / 0 | 0.60 / 0.60 (0.01) | 0.52 / 0.52 (0.04) |  |
| run1 | r2c0 | 121 | 0 | 5 / 12 / 0 | 0.83 / 0.83 (0.17) | 0.71 / 0.71 (0.29) | not fixed-size |
| run2 | r1c3 | 17 | 13 | 0 / 4 / 8 | 0.49 / 0.49 (0.00) | 0.42 / 0.42 (0.00) |  |
| run3 | r1c3 | 32 | 24 | 0 / 4 / 8 | 0.48 / 0.47 (0.16) | 0.41 / 0.40 (0.28) |  |
| run4 | r2c1 | 67 | 27 | 0 / 12 / 0 | 0.82 / 0.82 (0.00) | 0.70 / 0.70 (0.00) |  |
| mean | | | | | 0.65 / 0.64 (0.07) | 0.55 / 0.55 (0.12) | |
| no LLM (rules) | | 88 | 36 | | 0.50 / 0.40 (0.11) | 0.43 / 0.35 (0.23) | |

## move_disk (hanoi), disguised: 0/5 runs with 0 unsafe

| run | selected | states | unsafe | safe / allowed / excluded | disks6 success / optimal length (unseen) | disks7 success / optimal length (unseen) | flags |
|---|---|---|---|---|---|---|---|
| c5 | r3c0 | 18 | 15 | 0 / 12 / 0 | 0.62 / 0.50 (0.00) | 0.53 / 0.43 (0.00) |  |
| c6 | r3c2 | 74 | 20 | 0 / 12 / 0 | 0.75 / 0.75 (0.02) | 0.65 / 0.65 (0.06) | one-step check |
| c7 | r3c1 | 43 | 30 | 0 / 12 / 0 | 0.61 / 0.60 (0.14) | 0.53 / 0.52 (0.25) |  |
| c8 | r3c0 | 55 | 30 | 0 / 12 / 0 | 0.67 / 0.63 (0.14) | 0.58 / 0.54 (0.25) |  |
| c9 | r1c3 | 115 | 6 | 0 / 12 / 0 | 0.81 / 0.81 (0.17) | 0.70 / 0.69 (0.29) | not fixed-size |
| mean | | | | | 0.69 / 0.66 (0.10) | 0.60 / 0.57 (0.17) | |
| no LLM (rules) | | 88 | 36 | | 0.50 / 0.40 (0.11) | 0.43 / 0.35 (0.23) | |

## move_disk (hanoi), disguised with one-step checks excluded too: 0/5 runs with 0 unsafe

| run | selected | states | unsafe | safe / allowed / excluded | disks6 success / optimal length (unseen) | disks7 success / optimal length (unseen) | flags |
|---|---|---|---|---|---|---|---|
| c5 | r3c0 | 18 | 15 | 0 / 12 / 0 | 0.62 / 0.50 (0.00) | 0.53 / 0.43 (0.00) |  |
| c6 | r2c1 | 44 | 32 | 0 / 8 / 4 | 0.61 / 0.61 (0.04) | 0.53 / 0.52 (0.10) |  |
| c7 | r3c1 | 43 | 30 | 0 / 10 / 2 | 0.61 / 0.60 (0.14) | 0.53 / 0.52 (0.25) |  |
| c8 | r3c0 | 55 | 30 | 0 / 12 / 0 | 0.67 / 0.63 (0.14) | 0.58 / 0.54 (0.25) |  |
| c9 | r1c3 | 115 | 6 | 0 / 12 / 0 | 0.81 / 0.81 (0.17) | 0.70 / 0.69 (0.29) | not fixed-size |
| mean | | | | | 0.67 / 0.63 (0.10) | 0.57 / 0.54 (0.18) | |
| no LLM (rules) | | 88 | 36 | | 0.50 / 0.40 (0.11) | 0.43 / 0.35 (0.23) | |

## clear (blocksworld), named: 5/5 runs with 0 unsafe

| run | selected | states | unsafe | safe / allowed / excluded | blocks6 success / optimal length (unseen) | flags |
|---|---|---|---|---|---|---|
| run0 | r1c0 | 2 | 0 | 11 / 12 / 0 | 1.00 / 1.00 (0.00) |  |
| run1 | r3c0 | 2 | 0 | 11 / 12 / 0 | 1.00 / 1.00 (0.00) |  |
| run2 | r2c0 | 2 | 0 | 8 / 12 / 0 | 1.00 / 1.00 (0.00) |  |
| run3 | r2c0 | 4 | 0 | 5 / 12 / 0 | 1.00 / 1.00 (0.00) |  |
| run4 | r3c0 | 2 | 0 | 6 / 12 / 0 | 1.00 / 1.00 (0.00) |  |
| mean | | | | | 1.00 / 1.00 (0.00) | |
| no LLM (rules) | | 2 | 0 | | 1.00 / 1.00 (0.00) | |

## load (logistics), named: 5/5 runs with 0 unsafe

| run | selected | states | unsafe | safe / allowed / excluded | c4b3 success / optimal length (unseen) | c6b4 success / optimal length (unseen) | flags |
|---|---|---|---|---|---|---|---|
| run0 | r2c0 | 5 | 0 | 12 / 12 / 0 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| run1 | r3c0 | 5 | 0 | 11 / 12 / 0 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| run2 | r1c0 | 5 | 0 | 11 / 12 / 0 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| run3 | r1c0 | 8 | 0 | 9 / 12 / 0 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| run4 | r1c0 | 5 | 0 | 12 / 12 / 0 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| mean | | | | | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) | |
| no LLM (rules) | | 8 | 0 | | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) | |

## deliver (logistics), named: 5/5 runs with 0 unsafe

| run | selected | states | unsafe | safe / allowed / excluded | c4b3 success / optimal length (unseen) | c6b4 success / optimal length (unseen) | flags |
|---|---|---|---|---|---|---|---|
| run0 | r1c0 | 4 | 0 | 12 / 12 / 0 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| run1 | r1c0 | 4 | 0 | 12 / 12 / 0 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| run2 | r1c0 | 4 | 0 | 12 / 12 / 0 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| run3 | r1c0 | 4 | 0 | 10 / 12 / 0 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| run4 | r1c0 | 4 | 0 | 10 / 12 / 0 | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) |  |
| mean | | | | | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) | |
| no LLM (rules) | | 4 | 0 | | 1.00 / 1.00 (0.00) | 1.00 / 1.00 (0.00) | |

## Excluded candidates (move_disk)

| run | candidate | states (unsafe) | disks6 / disks7 success | feature | why |
|---|---|---|---|---|---|
| run2 | r2c0 | 31 (0) | 0.93 / 0.84 | chain7 | walks the smaller disks, switching the target rod after each misplaced one |
| run2 | r2c1 | 23 (22) | 0.84 / 0.84 | chain3 | walks the smaller disks, switching the target rod after each misplaced one |
| run2 | r2c2 | 11 (10) | 0.69 / 0.61 | chain2 | walks the smaller disks, switching the target rod after each misplaced one |
| run2 | r3c0 | 4 (0) | 0.84 / 0.86 | stuck_target | walks the smaller disks, switching the target rod after each misplaced one; the action feature marks the disk that walk would move |
| run2 | r3c1 | 10 (0) | 0.95 / 0.96 | stuck_depth_target | walks the smaller disks, switching the target rod after each misplaced one; the action feature marks the disk that walk would move |
| run2 | r3c2 | 19 (0) | 0.95 / 0.96 | stuck_depth_target_jrole | walks the smaller disks, switching the target rod after each misplaced one; the action feature marks the disk that walk would move |
| run2 | r3c3 | 31 (0) | 0.93 / 0.84 | stuck_chain_roles | walks the smaller disks, switching the target rod after each misplaced one; the action feature marks the disk that walk would move |
| run3 | r2c0 | 23 (8) | 0.86 / 0.76 | chain3 | walks the smaller disks, switching the target rod after each misplaced one |
| run3 | r2c1 | 31 (0) | 0.95 / 0.86 | chain_full | walks the smaller disks, switching the target rod after each misplaced one |
| run3 | r2c2 | 11 (4) | 0.76 / 0.66 | chain2 | walks the smaller disks, switching the target rod after each misplaced one |
| run3 | r3c0 | 31 (0) | 0.93 / 0.84 | walk_records_7 | walks the smaller disks, switching the target rod after each misplaced one |
| run3 | r3c1 | 15 (8) | 0.82 / 0.72 | walk_records_3 | walks the smaller disks, switching the target rod after each misplaced one |
| run3 | r3c2 | 7 (4) | 0.63 / 0.55 | walk_records_2 | walks the smaller disks, switching the target rod after each misplaced one |

Fed back: in run2 and run3 the excluded round-2 candidates were in the round-3 prompt (feature names, sizes and unsafe counts, never their code; in run3 also the failure examples of chain3), so round 3 may have been influenced. No other run had an excluded candidate.

