Box World transfer, tabular Q, 5 seeds: train 500k on 2 boxes then 300k on 3 (warm) vs 300k on 3 from scratch.

| abstraction | trained on 2 | jumpstart on 3 (step 0) | warm: final on 3 | warm: mean over 300k | scratch: final on 3 | scratch: mean over 300k |
|---|---|---|---|---|---|---|
| TRIM (ours) | 0.79 ± 0.07 | 0.50 ± 0.04 | 0.49 ± 0.11 | 0.45 ± 0.02 | 0.47 ± 0.12 | 0.32 ± 0.01 |
| D-FOCI (expert) | 0.42 ± 0.19 | 0.34 ± 0.24 | 0.16 ± 0.12 | 0.15 ± 0.04 | 0.13 ± 0.04 | 0.13 ± 0.02 |
| TRIM without derived nodes | 0.79 ± 0.07 | 0.71 ± 0.07 | 0.58 ± 0.09 | 0.65 ± 0.02 | 0.65 ± 0.09 | 0.48 ± 0.02 |
| Grounded TRIM | 0.85 ± 0.04 | 0.42 ± 0.10 | 0.07 ± 0.07 | 0.06 ± 0.01 | -- | -- |
| No abstraction | 0.35 ± 0.10 | 0.03 ± 0.06 | 0.07 ± 0.05 | 0.04 ± 0.01 | 0.07 ± 0.07 | 0.05 ± 0.01 |
