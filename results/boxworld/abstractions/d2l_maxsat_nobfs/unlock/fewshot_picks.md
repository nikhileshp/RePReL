# Box World unlock: D2L Max-SAT without BFS features

Protocol of bw_fewshot_picks. 5 seeds.

"settles >= 0.99" = the first checkpoint from which the mean over seeds stays at 0.99 or more to
the end of the run ("-" = never).

| op | test set | abstraction | start | 0k | 1k | 2k | 5k | 10k | 25k | 50k | mean over 0-10k | settles >= 0.99 | seeds at 1.00 at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| unlock | new6 | D2L Max-SAT, zero / non-zero (4 states, 4 unsafe) | warm | 0.030 | 0.162 | 0.195 | 0.455 | 0.902 | 0.991 | 0.982 | 0.470 | - | 1/5 |
| unlock | new6 | D2L Max-SAT, zero / non-zero (4 states, 4 unsafe) | cold | 0.053 | 0.114 | 0.153 | 0.348 | 0.917 | 0.864 | 0.953 | 0.433 | - | 3/5 |
| unlock | new6 | D2L Max-SAT, values (254 states, 7 unsafe) | warm | 0.053 | 0.142 | 0.245 | 0.611 | 0.939 | 0.997 | 1.000 | 0.579 | 16k | 5/5 |
| unlock | new6 | D2L Max-SAT, values (254 states, 7 unsafe) | cold | 0.053 | 0.142 | 0.245 | 0.611 | 0.939 | 0.997 | 1.000 | 0.579 | 16k | 5/5 |
| unlock | eight | D2L Max-SAT, zero / non-zero (4 states, 4 unsafe) | warm | 0.262 | 0.454 | 0.589 | 0.816 | 0.902 | 0.990 | 0.982 | 0.704 | - | 3/5 |
| unlock | eight | D2L Max-SAT, zero / non-zero (4 states, 4 unsafe) | cold | 0.033 | 0.223 | 0.315 | 0.567 | 0.870 | 0.939 | 0.952 | 0.548 | - | 0/5 |
| unlock | eight | D2L Max-SAT, values (254 states, 7 unsafe) | warm | 0.033 | 0.174 | 0.325 | 0.685 | 0.930 | 0.993 | 1.000 | 0.602 | 19k | 5/5 |
| unlock | eight | D2L Max-SAT, values (254 states, 7 unsafe) | cold | 0.033 | 0.174 | 0.325 | 0.685 | 0.930 | 0.993 | 1.000 | 0.602 | 19k | 5/5 |
| unlock | three | D2L Max-SAT, zero / non-zero (4 states, 4 unsafe) | warm | 0.133 | 0.342 | 0.483 | 0.730 | 0.884 | 0.959 | 0.999 | 0.647 | 47k | 4/5 |
| unlock | three | D2L Max-SAT, zero / non-zero (4 states, 4 unsafe) | cold | 0.333 | 0.259 | 0.378 | 0.720 | 0.844 | 0.990 | 0.975 | 0.622 | - | 4/5 |
| unlock | three | D2L Max-SAT, values (254 states, 7 unsafe) | warm | 0.333 | 0.250 | 0.369 | 0.676 | 0.881 | 0.996 | 1.000 | 0.605 | 50k | 5/5 |
| unlock | three | D2L Max-SAT, values (254 states, 7 unsafe) | cold | 0.333 | 0.250 | 0.369 | 0.676 | 0.881 | 0.996 | 1.000 | 0.605 | 50k | 5/5 |
