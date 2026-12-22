# Box World few-shot: tabular D2L k=5 without BFS features

Protocol of bw_fewshot_picks (bw_eval.fewshot to 50,000 steps). 5 seeds.

"settles >= 0.99" = the first checkpoint from which the mean over seeds stays at 0.99 or more to
the end of the run ("-" = never).

| op | test set | abstraction | start | 0k | 1k | 2k | 5k | 10k | 25k | 50k | mean over 0-10k | settles >= 0.99 | seeds at 1.00 at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pick_key | new6 | Ours r14c2 (449 states, 0 unsafe) | warm | 0.762 | 0.919 | 0.930 | 0.964 | 0.980 | 0.999 | 0.999 | 0.940 | 15k | 3/5 |
| pick_key | new6 | Ours r14c2 (449 states, 0 unsafe) | cold | 0.125 | 0.237 | 0.365 | 0.767 | 0.957 | 0.990 | 1.000 | 0.654 | 49k | 5/5 |
| pick_key | new6 | D2L k=5 all (62 features, 32 states, 28 unsafe) | warm | 0.102 | 0.101 | 0.095 | 0.114 | 0.110 | 0.088 | 0.088 | 0.101 | - | 0/5 |
| pick_key | new6 | D2L k=5 all (62 features, 32 states, 28 unsafe) | cold | 0.125 | 0.095 | 0.097 | 0.084 | 0.102 | 0.096 | 0.119 | 0.102 | - | 0/5 |
| pick_key | new6 | D2L k=5 greedy (2 features, 30 states, 26 unsafe) | warm | 0.096 | 0.083 | 0.113 | 0.094 | 0.098 | 0.092 | 0.097 | 0.104 | - | 0/5 |
| pick_key | new6 | D2L k=5 greedy (2 features, 30 states, 26 unsafe) | cold | 0.125 | 0.092 | 0.099 | 0.103 | 0.082 | 0.097 | 0.100 | 0.101 | - | 0/5 |
| pick_key | eight | Ours r14c2 (449 states, 0 unsafe) | warm | 0.881 | 0.883 | 0.895 | 0.838 | 0.889 | 0.947 | 0.971 | 0.865 | - | 0/5 |
| pick_key | eight | Ours r14c2 (449 states, 0 unsafe) | cold | 0.111 | 0.185 | 0.234 | 0.351 | 0.461 | 0.890 | 0.980 | 0.310 | - | 0/5 |
| pick_key | eight | D2L k=5 all (62 features, 32 states, 28 unsafe) | warm | 0.111 | 0.070 | 0.078 | 0.066 | 0.064 | 0.072 | 0.072 | 0.072 | - | 0/5 |
| pick_key | eight | D2L k=5 all (62 features, 32 states, 28 unsafe) | cold | 0.111 | 0.070 | 0.078 | 0.066 | 0.064 | 0.072 | 0.072 | 0.072 | - | 0/5 |
| pick_key | eight | D2L k=5 greedy (2 features, 30 states, 26 unsafe) | warm | 0.059 | 0.060 | 0.059 | 0.071 | 0.068 | 0.073 | 0.077 | 0.064 | - | 0/5 |
| pick_key | eight | D2L k=5 greedy (2 features, 30 states, 26 unsafe) | cold | 0.111 | 0.058 | 0.071 | 0.073 | 0.075 | 0.050 | 0.068 | 0.076 | - | 0/5 |
| pick_key | three | Ours r14c2 (449 states, 0 unsafe) | warm | 0.760 | 0.830 | 0.808 | 0.837 | 0.904 | 0.936 | 0.964 | 0.843 | - | 0/5 |
| pick_key | three | Ours r14c2 (449 states, 0 unsafe) | cold | 0.088 | 0.163 | 0.193 | 0.287 | 0.419 | 0.900 | 0.993 | 0.280 | 50k | 1/5 |
| pick_key | three | D2L k=5 all (62 features, 32 states, 28 unsafe) | warm | 0.088 | 0.061 | 0.076 | 0.075 | 0.062 | 0.096 | 0.067 | 0.078 | - | 0/5 |
| pick_key | three | D2L k=5 all (62 features, 32 states, 28 unsafe) | cold | 0.088 | 0.061 | 0.076 | 0.075 | 0.062 | 0.096 | 0.067 | 0.078 | - | 0/5 |
| pick_key | three | D2L k=5 greedy (2 features, 30 states, 26 unsafe) | warm | 0.088 | 0.072 | 0.084 | 0.071 | 0.101 | 0.100 | 0.076 | 0.080 | - | 0/5 |
| pick_key | three | D2L k=5 greedy (2 features, 30 states, 26 unsafe) | cold | 0.088 | 0.072 | 0.084 | 0.071 | 0.101 | 0.100 | 0.076 | 0.080 | - | 0/5 |
| unlock | new6 | Ours r2c0 (153 states, 0 unsafe) | warm | 0.758 | 0.926 | 0.926 | 0.986 | 0.997 | 1.000 | 1.000 | 0.952 | 10k | 5/5 |
| unlock | new6 | Ours r2c0 (153 states, 0 unsafe) | cold | 0.053 | 0.120 | 0.305 | 0.864 | 0.997 | 1.000 | 1.000 | 0.682 | 9k | 5/5 |
| unlock | new6 | D2L k=5 all (53 features, 18 states, 14 unsafe) | warm | 0.045 | 0.177 | 0.198 | 0.274 | 0.353 | 0.256 | 0.356 | 0.272 | - | 0/5 |
| unlock | new6 | D2L k=5 all (53 features, 18 states, 14 unsafe) | cold | 0.053 | 0.103 | 0.214 | 0.398 | 0.197 | 0.339 | 0.300 | 0.221 | - | 0/5 |
| unlock | new6 | D2L k=5 greedy (0 features, 1 states, 1 unsafe) | warm | 0.030 | 0.033 | 0.130 | 0.039 | 0.050 | 0.106 | 0.065 | 0.078 | - | 0/5 |
| unlock | new6 | D2L k=5 greedy (0 features, 1 states, 1 unsafe) | cold | 0.053 | 0.112 | 0.088 | 0.088 | 0.039 | 0.161 | 0.029 | 0.089 | - | 0/5 |
| unlock | eight | Ours r2c0 (153 states, 0 unsafe) | warm | 1.000 | 1.000 | 0.993 | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 0k | 5/5 |
| unlock | eight | Ours r2c0 (153 states, 0 unsafe) | cold | 0.033 | 0.349 | 0.370 | 0.870 | 1.000 | 1.000 | 1.000 | 0.717 | 9k | 5/5 |
| unlock | eight | D2L k=5 all (53 features, 18 states, 14 unsafe) | warm | 0.033 | 0.054 | 0.041 | 0.005 | 0.036 | 0.015 | 0.043 | 0.027 | - | 0/5 |
| unlock | eight | D2L k=5 all (53 features, 18 states, 14 unsafe) | cold | 0.033 | 0.054 | 0.041 | 0.005 | 0.036 | 0.015 | 0.043 | 0.027 | - | 0/5 |
| unlock | eight | D2L k=5 greedy (0 features, 1 states, 1 unsafe) | warm | 0.057 | 0.041 | 0.034 | 0.046 | 0.072 | 0.046 | 0.054 | 0.048 | - | 0/5 |
| unlock | eight | D2L k=5 greedy (0 features, 1 states, 1 unsafe) | cold | 0.033 | 0.034 | 0.046 | 0.007 | 0.036 | 0.025 | 0.025 | 0.042 | - | 0/5 |
| unlock | three | Ours r2c0 (153 states, 0 unsafe) | warm | 0.904 | 0.950 | 0.964 | 0.982 | 0.987 | 1.000 | 1.000 | 0.975 | 11k | 5/5 |
| unlock | three | Ours r2c0 (153 states, 0 unsafe) | cold | 0.333 | 0.279 | 0.486 | 0.901 | 0.994 | 1.000 | 1.000 | 0.762 | 9k | 5/5 |
| unlock | three | D2L k=5 all (53 features, 18 states, 14 unsafe) | warm | 0.333 | 0.087 | 0.111 | 0.169 | 0.243 | 0.443 | 0.483 | 0.210 | - | 0/5 |
| unlock | three | D2L k=5 all (53 features, 18 states, 14 unsafe) | cold | 0.333 | 0.087 | 0.111 | 0.169 | 0.243 | 0.443 | 0.483 | 0.210 | - | 0/5 |
| unlock | three | D2L k=5 greedy (0 features, 1 states, 1 unsafe) | warm | 0.081 | 0.055 | 0.052 | 0.108 | 0.062 | 0.071 | 0.053 | 0.077 | - | 0/5 |
| unlock | three | D2L k=5 greedy (0 features, 1 states, 1 unsafe) | cold | 0.333 | 0.061 | 0.096 | 0.040 | 0.124 | 0.041 | 0.053 | 0.093 | - | 0/5 |
