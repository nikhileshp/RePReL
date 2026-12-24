Whole task on eight maps drawn for this comparison. Mean over the maps of a size, the proposal runs and five seeds; Q-values of sixteen training maps.

| size | abstraction | zero-shot | states without a value | 50,000 steps | per run |
|---|---|---|---|---|---|
| 5x5 | loop4_split | 0.150 | 0.16 | 0.946 | 0.95 0.93 1.00 0.91 0.94 |
| 5x5 | loop16 | 0.063 | 0.33 | 0.934 | 1.00 0.98 1.00 0.68 1.00 |
| 5x5 | loop16_split | 0.082 | 0.33 | 0.961 | 1.00 1.00 1.00 0.81 1.00 |
| 5x5 | loop16_more | 0.015 | 0.41 | 0.987 | 1.00 1.00 1.00 0.94 1.00 |
| 5x5 | loop16_more_split | 0.026 | 0.41 | 1.000 | 1.00 1.00 1.00 1.00 1.00 |
| 5x5 | expert | 0.000 | 0.93 | 1.000 | 1.00 |
| 5x5 | refined | 0.000 | 1.00 | 1.000 | 1.00 |
| 5x5 | none | 0.000 | 1.00 | 0.000 | 0.00 |
| 6x6 | loop4_split | 0.054 | 0.19 | 0.818 | 0.76 0.89 0.80 0.72 0.92 |
| 6x6 | loop16 | 0.009 | 0.41 | 0.669 | 1.00 0.70 0.83 0.05 0.78 |
| 6x6 | loop16_split | 0.007 | 0.41 | 0.767 | 1.00 0.86 0.91 0.10 0.97 |
| 6x6 | loop16_more | 0.002 | 0.48 | 0.799 | 1.00 0.87 0.97 0.37 0.79 |
| 6x6 | loop16_more_split | 0.001 | 0.48 | 0.887 | 1.00 0.98 0.95 0.53 0.97 |
| 6x6 | expert | 0.000 | 0.94 | 0.999 | 1.00 |
| 6x6 | refined | 0.000 | 1.00 | 1.000 | 1.00 |
| 6x6 | none | 0.000 | 1.00 | 0.000 | 0.00 |

On the sixteen training maps, per run:

| abstraction | operator | abstract states | unsafe | mean Q-value error |
|---|---|---|---|---|
| loop4_split | pickup | 307 296 447 226 404 | 8 10 0 18 0 | 0.0386 0.0592 0.0155 0.103 0.0049 |
| loop4_split | drop | 194 402 423 543 343 | 8 3 3 3 2 | 0.0332 0.0129 0.00795 0.0119 0.0207 |
| loop16 | pickup | 576 382 310 152 382 | 3 16 10 24 16 | 0.0151 0.0875 0.0784 0.142 0.0875 |
| loop16 | drop | 800 195 800 158 382 | 0 1 0 19 16 | 0 0.149 0 0.138 0.0871 |
| loop16_split | pickup | 593 532 402 244 529 | 2 3 1 13 3 | 0.00636 0.0122 0.0221 0.0813 0.0151 |
| loop16_split | drop | 800 322 800 325 539 | 0 1 0 4 1 | 0 0.00437 0 0.0336 0.00779 |
| loop16_more | pickup | 578 397 374 162 397 | 2 3 1 13 3 | 0.0146 0.0742 0.0356 0.146 0.0742 |
| loop16_more | drop | 800 674 800 514 398 | 0 0 0 1 1 | 0 0.00146 0 0.0327 0.0738 |
| loop16_more_split | pickup | 593 532 408 257 529 | 2 3 1 13 3 | 0.00636 0.0122 0.0211 0.0813 0.0151 |
| loop16_more_split | drop | 800 676 800 549 539 | 0 0 0 1 1 | 0 0.000486 0 0.00682 0.00779 |
| expert | pickup | 260 | 21 | 0.0962 |
| expert | drop | 260 | 21 | 0.0958 |
| refined | pickup | 808 | 0 | 2.45e-16 |
| refined | drop | 808 | 0 | 0 |
| none | pickup | 4.52e+04 | 0 | 0 |
| none | drop | 2.58e+04 | 0 | 0 |
