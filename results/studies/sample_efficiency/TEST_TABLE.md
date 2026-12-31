Whole task, zero-shot, larger maps, mean of 5 runs. Intervals resample runs and maps.

| Domain | Steps | Fixed | Staged | Staged minus Fixed |
|---|---|---|---|---|
| goldminer | 100k | 0.643 | 0.800 | +0.157 [+0.000, +0.477] |
| goldminer | 300k | 0.727 | 0.992 | +0.265 [+0.027, +0.646] |
| goldminer | 1000k | 0.962 | 1.000 | +0.038 [+0.000, +0.119] |
| goldminer | 3000k | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| craftworld | 100k | 0.985 | 0.968 | -0.017 [-0.040, -0.003] |
| craftworld | 300k | 0.949 | 0.967 | +0.018 [-0.041, +0.097] |
| craftworld | 1000k | 0.983 | 0.983 | +0.000 [-0.010, +0.011] |
| craftworld | 3000k | 0.985 | 0.963 | -0.023 [-0.047, -0.005] |

Bar 1, Fixed at 1M minus Fixed at 3M (at least -.05 in both domains):
  goldminer: -0.038 [-0.119, +0.000]
  craftworld: -0.003 [-0.014, +0.000]
Bar 3, Staged minus Fixed, mean of the domains:
  mean of 100k and 300k (at least +.10): +0.106 [+0.013, +0.215]
  3M (at least -.05): -0.011 [-0.024, -0.002]

Success of each of the five runs (mean over the three sizes):

| Domain | Steps | Fixed | Staged |
|---|---|---|---|
| goldminer | 100k | 0.00 1.00 1.00 1.00 0.21 | 0.00 1.00 1.00 1.00 1.00 |
| goldminer | 300k | 1.00 0.00 0.88 0.88 0.88 | 0.96 1.00 1.00 1.00 1.00 |
| goldminer | 1000k | 0.81 1.00 1.00 1.00 1.00 | 1.00 1.00 1.00 1.00 1.00 |
| goldminer | 3000k | 1.00 1.00 1.00 1.00 1.00 | 1.00 1.00 1.00 1.00 1.00 |
| craftworld | 100k | 0.99 0.99 0.99 0.99 0.99 | 0.95 0.96 0.99 0.99 0.96 |
| craftworld | 300k | 0.99 0.97 0.99 0.99 0.82 | 0.92 0.97 0.99 0.97 0.99 |
| craftworld | 1000k | 0.99 0.99 0.97 0.99 0.99 | 0.99 0.97 0.99 0.99 0.99 |
| craftworld | 3000k | 0.99 0.99 0.99 0.99 0.99 | 0.99 0.93 0.96 0.97 0.97 |
