# Office and Box World reference rows (no loop): D-FOCI (Table 1) and full state

Learner, reward, budget (100,000 steps) and fitted schedule as the loop's final training; seeds 3000-3009. Start states: Office all 94; Box World a fixed sample of 5,000 `reset` draws. Box World: 6 x 6, two locks, fixed colours (README 3e).

| domain | abstraction | final success, median (min-max) | start-state success, median (min-max) | mean length over starts, median | reaches 0.9 (runs) | first 0.9 step, median | Q-table keys, median |
|---|---|---|---|---|---|---|---|
| office | D-FOCI (1a) | 1 (1-1) | 1 (1-1) | 32.1 | 10/10 | 40,048 | 320 |
| office | full state | 0.5 (0-0.65) | 0.42 (0-0.564) | 188.7 | 0/10 | - | 5,170 |
| boxworld | D-FOCI (1a) | 0.35 (0.2-0.55) | 0.383 (0.314-0.462) | 137.3 | 0/10 | - | 896 |
| boxworld | full state | 0.2 (0.1-0.35) | 0.198 (0.169-0.226) | 183.0 | 0/10 | - | 23,111 |

### office: loop runs of the same seeds

| condition | final success, median (min-max) | same history as D-FOCI |
|---|---|---|
| 1b | 1 (1-1) | 7/10 |
| 1d | 1 (1-1) | 10/10 |
| 1g | 0 (0-0) | 0/10 |
| 1g+static | 1 (1-1) | 0/10 |

### boxworld: loop runs of the same seeds

| condition | final success, median (min-max) | same history as D-FOCI |
|---|---|---|
| 1b | 0.475 (0.4-0.7) | 0/10 |
| 1d | 0.7 (0.55-0.8) | 0/10 |
| 1g | 0.7 (0.55-0.8) | 0/10 |

