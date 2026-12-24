Whole task on the eight new maps. Mean over the maps of a size, five proposal runs and five seeds.

| size | training | zero-shot | states without a value | 50,000 steps | per run |
|---|---|---|---|---|---|
| 5x5 | as is, 4 maps (exact Q) | 0.017 | 0.39 | 0.850 | 0.96 0.79 0.73 0.77 1.00 |
| 5x5 | split, 4 maps (exact Q) | 0.018 | 0.39 | 0.868 | 0.94 0.78 0.72 0.90 1.00 |
| 5x5 | split_4 | 0.018 | 0.39 | 0.866 | 0.94 0.77 0.72 0.90 1.00 |
| 5x5 | as_is_16 | 0.177 | 0.14 | 0.856 | 0.96 0.78 0.71 0.83 1.00 |
| 5x5 | split_16 | 0.170 | 0.14 | 0.952 | 0.95 1.00 0.88 0.93 1.00 |
| 6x6 | as is, 4 maps (exact Q) | 0.003 | 0.44 | 0.551 | 0.25 0.57 0.84 0.40 0.70 |
| 6x6 | split, 4 maps (exact Q) | 0.003 | 0.44 | 0.619 | 0.51 0.62 0.83 0.39 0.75 |
| 6x6 | split_4 | 0.003 | 0.44 | 0.621 | 0.52 0.62 0.83 0.39 0.75 |
| 6x6 | as_is_16 | 0.030 | 0.23 | 0.536 | 0.25 0.59 0.78 0.39 0.67 |
| 6x6 | split_16 | 0.023 | 0.23 | 0.668 | 0.59 0.60 0.86 0.54 0.75 |

| training | operator | abstract states | unsafe | mean Q-value error |
|---|---|---|---|---|
| split_4 | pickup | 132 -> 146 | 0.4 -> 0 | 0.0369 -> 0.0128 |
| split_4 | drop | 127 -> 148 | 0 -> 0 | 0.0457 -> 0.0054 |
| as_is_16 | pickup | 274 -> 274 | 14.4 -> 14.4 | 0.0876 -> 0.0876 |
| as_is_16 | drop | 269 -> 269 | 15 -> 15 | 0.0927 -> 0.0927 |
| split_16 | pickup | 274 -> 336 | 14.4 -> 7.2 | 0.0876 -> 0.0442 |
| split_16 | drop | 269 -> 381 | 15 -> 3.8 | 0.0927 -> 0.0173 |
