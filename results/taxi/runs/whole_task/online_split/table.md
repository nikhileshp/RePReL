Whole task on the eight new maps, splits on the new map (tau 0.25). Mean over the maps of a size, five proposal runs, five seeds. States: both operators, on the map.

| size | learner | 0k | 5k | 10k | 25k | 50k | states before | after |
|---|---|---|---|---|---|---|---|---|
| 5x5 | as is | 0.04 | 0.32 | 0.57 | 0.82 | 0.85 |  |  |
| 5x5 | tau0.25 | 0.04 | 0.30 | 0.62 | 0.84 | 0.92 | 135 | 137 |
| 5x5 | tau0.25_random | 0.04 | 0.30 | 0.61 | 0.84 | 0.92 | 135 | 137 |
| 5x5 | dfoci | 0.00 | 0.02 | 0.39 | 1.00 | 1.00 |  |  |
| 5x5 | as is, 50k per run | 0.96 | 0.79 | 0.73 | 0.77 | 1.00 | | |
| 5x5 | tau0.25, 50k per run | 0.96 | 0.93 | 0.81 | 0.89 | 1.00 | | |
| 6x6 | as is | 0.01 | 0.01 | 0.03 | 0.29 | 0.55 |  |  |
| 6x6 | tau0.25 | 0.01 | 0.01 | 0.03 | 0.33 | 0.61 | 184 | 191 |
| 6x6 | tau0.25_random | 0.01 | 0.01 | 0.03 | 0.33 | 0.63 | 184 | 191 |
| 6x6 | dfoci | 0.00 | 0.00 | 0.00 | 0.62 | 1.00 |  |  |
| 6x6 | as is, 50k per run | 0.25 | 0.57 | 0.84 | 0.40 | 0.70 | | |
| 6x6 | tau0.25, 50k per run | 0.44 | 0.59 | 0.90 | 0.39 | 0.74 | | |
