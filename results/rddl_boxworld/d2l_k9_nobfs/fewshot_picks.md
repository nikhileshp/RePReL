# Box World few-shot: tabular D2L k=9 without BFS features

Protocol of bw_fewshot_picks (bw_eval.fewshot to 50,000 steps). 5 seeds.

"settles >= 0.99" = the first checkpoint from which the mean over seeds stays at 0.99 or more to
the end of the run ("-" = never).

| op | test set | abstraction | start | 0k | 1k | 2k | 5k | 10k | 25k | 50k | mean over 0-10k | settles >= 0.99 | seeds at 1.00 at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pick_key | new6 | Ours r10c3 (286 states, 11 unsafe) | warm | 0.920 | 0.971 | 0.966 | 0.987 | 0.987 | 0.989 | 0.992 | 0.977 | 50k | 1/5 |
| pick_key | new6 | Ours r10c3 (286 states, 11 unsafe) | cold | 0.125 | 0.246 | 0.393 | 0.643 | 0.943 | 0.992 | 0.992 | 0.617 | 44k | 0/5 |
| pick_key | new6 | D2L k=9 all (1128 features, 4003 states, 89 unsafe) | warm | 0.123 | 0.137 | 0.152 | 0.195 | 0.261 | 0.416 | 0.640 | 0.194 | - | 0/5 |
| pick_key | new6 | D2L k=9 all (1128 features, 4003 states, 89 unsafe) | cold | 0.125 | 0.136 | 0.153 | 0.193 | 0.239 | 0.385 | 0.653 | 0.186 | - | 0/5 |
| pick_key | new6 | D2L k=9 greedy (14 features, 3999 states, 89 unsafe) | warm | 0.123 | 0.137 | 0.152 | 0.196 | 0.263 | 0.424 | 0.661 | 0.193 | - | 0/5 |
| pick_key | new6 | D2L k=9 greedy (14 features, 3999 states, 89 unsafe) | cold | 0.125 | 0.136 | 0.153 | 0.193 | 0.238 | 0.408 | 0.649 | 0.187 | - | 0/5 |
| pick_key | eight | Ours r10c3 (286 states, 11 unsafe) | warm | 0.960 | 0.982 | 0.974 | 0.939 | 0.955 | 0.978 | 0.991 | 0.966 | 50k | 0/5 |
| pick_key | eight | Ours r10c3 (286 states, 11 unsafe) | cold | 0.111 | 0.090 | 0.152 | 0.284 | 0.471 | 0.921 | 0.996 | 0.261 | 42k | 0/5 |
| pick_key | eight | D2L k=9 all (1128 features, 4003 states, 89 unsafe) | warm | 0.111 | 0.110 | 0.110 | 0.110 | 0.119 | 0.159 | 0.214 | 0.113 | - | 0/5 |
| pick_key | eight | D2L k=9 all (1128 features, 4003 states, 89 unsafe) | cold | 0.111 | 0.110 | 0.110 | 0.110 | 0.119 | 0.159 | 0.214 | 0.113 | - | 0/5 |
| pick_key | eight | D2L k=9 greedy (14 features, 3999 states, 89 unsafe) | warm | 0.111 | 0.108 | 0.110 | 0.108 | 0.104 | 0.160 | 0.200 | 0.104 | - | 0/5 |
| pick_key | eight | D2L k=9 greedy (14 features, 3999 states, 89 unsafe) | cold | 0.111 | 0.108 | 0.110 | 0.108 | 0.104 | 0.160 | 0.200 | 0.104 | - | 0/5 |
| pick_key | three | Ours r10c3 (286 states, 11 unsafe) | warm | 0.928 | 0.945 | 0.944 | 0.961 | 0.971 | 0.986 | 0.991 | 0.956 | 50k | 0/5 |
| pick_key | three | Ours r10c3 (286 states, 11 unsafe) | cold | 0.088 | 0.120 | 0.167 | 0.340 | 0.561 | 0.971 | 0.998 | 0.329 | 39k | 2/5 |
| pick_key | three | D2L k=9 all (1128 features, 4003 states, 89 unsafe) | warm | 0.088 | 0.092 | 0.099 | 0.126 | 0.181 | 0.246 | 0.401 | 0.126 | - | 0/5 |
| pick_key | three | D2L k=9 all (1128 features, 4003 states, 89 unsafe) | cold | 0.088 | 0.092 | 0.099 | 0.126 | 0.181 | 0.246 | 0.401 | 0.126 | - | 0/5 |
| pick_key | three | D2L k=9 greedy (14 features, 3999 states, 89 unsafe) | warm | 0.088 | 0.098 | 0.111 | 0.127 | 0.154 | 0.231 | 0.369 | 0.126 | - | 0/5 |
| pick_key | three | D2L k=9 greedy (14 features, 3999 states, 89 unsafe) | cold | 0.088 | 0.098 | 0.111 | 0.127 | 0.154 | 0.231 | 0.369 | 0.126 | - | 0/5 |
| unlock | new6 | Ours r2c0 (153 states, 0 unsafe) | warm | 0.758 | 0.926 | 0.926 | 0.986 | 0.997 | 1.000 | 1.000 | 0.952 | 10k | 5/5 |
| unlock | new6 | Ours r2c0 (153 states, 0 unsafe) | cold | 0.053 | 0.120 | 0.305 | 0.864 | 0.997 | 1.000 | 1.000 | 0.682 | 9k | 5/5 |
| unlock | new6 | D2L k=9 all (692 features, 244 states, 8 unsafe) | warm | 0.053 | 0.159 | 0.265 | 0.626 | 0.973 | 1.000 | 1.000 | 0.567 | 16k | 5/5 |
| unlock | new6 | D2L k=9 all (692 features, 244 states, 8 unsafe) | cold | 0.053 | 0.159 | 0.265 | 0.626 | 0.973 | 1.000 | 1.000 | 0.567 | 16k | 5/5 |
| unlock | new6 | D2L k=9 greedy (6 features, 238 states, 8 unsafe) | warm | 0.053 | 0.188 | 0.294 | 0.703 | 0.961 | 1.000 | 1.000 | 0.615 | 19k | 5/5 |
| unlock | new6 | D2L k=9 greedy (6 features, 238 states, 8 unsafe) | cold | 0.053 | 0.165 | 0.303 | 0.656 | 0.976 | 1.000 | 1.000 | 0.594 | 16k | 5/5 |
| unlock | eight | Ours r2c0 (153 states, 0 unsafe) | warm | 1.000 | 1.000 | 0.993 | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 0k | 5/5 |
| unlock | eight | Ours r2c0 (153 states, 0 unsafe) | cold | 0.033 | 0.349 | 0.370 | 0.870 | 1.000 | 1.000 | 1.000 | 0.717 | 9k | 5/5 |
| unlock | eight | D2L k=9 all (692 features, 244 states, 8 unsafe) | warm | 0.033 | 0.207 | 0.352 | 0.790 | 0.974 | 1.000 | 1.000 | 0.637 | 14k | 5/5 |
| unlock | eight | D2L k=9 all (692 features, 244 states, 8 unsafe) | cold | 0.033 | 0.207 | 0.352 | 0.790 | 0.974 | 1.000 | 1.000 | 0.637 | 14k | 5/5 |
| unlock | eight | D2L k=9 greedy (6 features, 238 states, 8 unsafe) | warm | 0.033 | 0.156 | 0.207 | 0.446 | 0.680 | 0.848 | 0.872 | 0.411 | - | 0/5 |
| unlock | eight | D2L k=9 greedy (6 features, 238 states, 8 unsafe) | cold | 0.033 | 0.156 | 0.207 | 0.446 | 0.680 | 0.848 | 0.872 | 0.411 | - | 0/5 |
| unlock | three | Ours r2c0 (153 states, 0 unsafe) | warm | 0.904 | 0.950 | 0.964 | 0.982 | 0.987 | 1.000 | 1.000 | 0.975 | 11k | 5/5 |
| unlock | three | Ours r2c0 (153 states, 0 unsafe) | cold | 0.333 | 0.279 | 0.486 | 0.901 | 0.994 | 1.000 | 1.000 | 0.762 | 9k | 5/5 |
| unlock | three | D2L k=9 all (692 features, 244 states, 8 unsafe) | warm | 0.333 | 0.239 | 0.353 | 0.770 | 0.967 | 1.000 | 1.000 | 0.692 | 12k | 5/5 |
| unlock | three | D2L k=9 all (692 features, 244 states, 8 unsafe) | cold | 0.333 | 0.239 | 0.353 | 0.770 | 0.967 | 1.000 | 1.000 | 0.692 | 12k | 5/5 |
| unlock | three | D2L k=9 greedy (6 features, 238 states, 8 unsafe) | warm | 0.333 | 0.286 | 0.348 | 0.815 | 0.997 | 1.000 | 1.000 | 0.709 | 13k | 5/5 |
| unlock | three | D2L k=9 greedy (6 features, 238 states, 8 unsafe) | cold | 0.333 | 0.286 | 0.348 | 0.815 | 0.997 | 1.000 | 1.000 | 0.709 | 13k | 5/5 |
