# Box World few-shot of the picked candidates

Tabular Q-learning as bw_eval.fewshot (alpha 0.1, epsilon 0.1, 100-step episodes), success over 400 sampled start states per seed (all if fewer), greedy ties: first in order. Warm = mean training Q*, unseen pairs at the mean training value; cold = every pair at that value. 5 seeds.

"settles >= 0.99" = the first checkpoint from which the mean over seeds stays at 0.99 or more to
the end of the run ("-" = never).

| op | test set | abstraction | start | 0k | 1k | 2k | 5k | 10k | 25k | 50k | mean over 0-10k | settles >= 0.99 | seeds at 1.00 at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pick_key | new6 | Ours r10c3 (286 states, 11 unsafe) | warm | 0.920 | 0.971 | 0.966 | 0.987 | 0.987 | 0.989 | 0.992 | 0.977 | 50k | 1/5 |
| pick_key | new6 | Ours r10c3 (286 states, 11 unsafe) | cold | 0.125 | 0.246 | 0.393 | 0.643 | 0.943 | 0.992 | 0.992 | 0.617 | 44k | 0/5 |
| pick_key | new6 | r14c2 (449 states, 0 unsafe), excluded: solves the problem | warm | 0.762 | 0.919 | 0.930 | 0.964 | 0.980 | 0.999 | 0.999 | 0.940 | 15k | 3/5 |
| pick_key | new6 | r14c2 (449 states, 0 unsafe), excluded: solves the problem | cold | 0.125 | 0.237 | 0.365 | 0.767 | 0.957 | 0.990 | 1.000 | 0.654 | 49k | 5/5 |
| pick_key | new6 | r10c0 (24 states, 12 unsafe), held-out pick | warm | 0.977 | 0.980 | 0.979 | 0.989 | 0.986 | 0.992 | 0.991 | 0.984 | 39k | 0/5 |
| pick_key | new6 | r10c0 (24 states, 12 unsafe), held-out pick | cold | 0.125 | 0.383 | 0.586 | 0.970 | 0.985 | 0.989 | 0.989 | 0.798 | - | 0/5 |
| pick_key | eight | Ours r10c3 (286 states, 11 unsafe) | warm | 0.960 | 0.982 | 0.974 | 0.939 | 0.955 | 0.978 | 0.991 | 0.966 | 50k | 0/5 |
| pick_key | eight | Ours r10c3 (286 states, 11 unsafe) | cold | 0.111 | 0.090 | 0.152 | 0.284 | 0.471 | 0.921 | 0.996 | 0.261 | 42k | 0/5 |
| pick_key | eight | r14c2 (449 states, 0 unsafe), excluded: solves the problem | warm | 0.881 | 0.883 | 0.895 | 0.838 | 0.889 | 0.947 | 0.971 | 0.865 | - | 0/5 |
| pick_key | eight | r14c2 (449 states, 0 unsafe), excluded: solves the problem | cold | 0.111 | 0.185 | 0.234 | 0.351 | 0.461 | 0.890 | 0.980 | 0.310 | - | 0/5 |
| pick_key | eight | r10c0 (24 states, 12 unsafe), held-out pick | warm | 0.984 | 0.935 | 0.888 | 0.883 | 0.944 | 0.980 | 0.998 | 0.912 | 50k | 2/5 |
| pick_key | eight | r10c0 (24 states, 12 unsafe), held-out pick | cold | 0.111 | 0.181 | 0.279 | 0.638 | 0.994 | 0.998 | 0.977 | 0.606 | - | 1/5 |
| pick_key | three | Ours r10c3 (286 states, 11 unsafe) | warm | 0.928 | 0.945 | 0.944 | 0.961 | 0.971 | 0.986 | 0.991 | 0.956 | 50k | 0/5 |
| pick_key | three | Ours r10c3 (286 states, 11 unsafe) | cold | 0.088 | 0.120 | 0.167 | 0.340 | 0.561 | 0.971 | 0.998 | 0.329 | 39k | 2/5 |
| pick_key | three | r14c2 (449 states, 0 unsafe), excluded: solves the problem | warm | 0.760 | 0.830 | 0.808 | 0.837 | 0.904 | 0.936 | 0.964 | 0.843 | - | 0/5 |
| pick_key | three | r14c2 (449 states, 0 unsafe), excluded: solves the problem | cold | 0.088 | 0.163 | 0.193 | 0.287 | 0.419 | 0.900 | 0.993 | 0.280 | 50k | 1/5 |
| pick_key | three | r10c0 (24 states, 12 unsafe), held-out pick | warm | 0.954 | 0.940 | 0.959 | 0.983 | 0.979 | 0.994 | 0.997 | 0.970 | 41k | 4/5 |
| pick_key | three | r10c0 (24 states, 12 unsafe), held-out pick | cold | 0.088 | 0.177 | 0.235 | 0.629 | 0.974 | 1.000 | 0.998 | 0.579 | 50k | 4/5 |
| unlock | new6 | Ours r2c0 (153 states, 0 unsafe) | warm | 0.758 | 0.926 | 0.926 | 0.986 | 0.997 | 1.000 | 1.000 | 0.952 | 10k | 5/5 |
| unlock | new6 | Ours r2c0 (153 states, 0 unsafe) | cold | 0.053 | 0.120 | 0.305 | 0.864 | 0.997 | 1.000 | 1.000 | 0.682 | 9k | 5/5 |
| unlock | new6 | r3c0 (97 states, 0 unsafe) | warm | 0.917 | 0.959 | 0.979 | 0.992 | 0.991 | 1.000 | 1.000 | 0.982 | 10k | 5/5 |
| unlock | new6 | r3c0 (97 states, 0 unsafe) | cold | 0.053 | 0.279 | 0.250 | 0.959 | 0.992 | 1.000 | 1.000 | 0.697 | 8k | 5/5 |
| unlock | new6 | r1c1 (17 states, 3 unsafe), held-out pick | warm | 0.955 | 0.903 | 0.898 | 0.956 | 0.906 | 0.958 | 0.947 | 0.930 | - | 0/5 |
| unlock | new6 | r1c1 (17 states, 3 unsafe), held-out pick | cold | 0.053 | 0.317 | 0.615 | 0.926 | 0.961 | 0.958 | 0.927 | 0.768 | - | 0/5 |
| unlock | eight | Ours r2c0 (153 states, 0 unsafe) | warm | 1.000 | 1.000 | 0.993 | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 0k | 5/5 |
| unlock | eight | Ours r2c0 (153 states, 0 unsafe) | cold | 0.033 | 0.349 | 0.370 | 0.870 | 1.000 | 1.000 | 1.000 | 0.717 | 9k | 5/5 |
| unlock | eight | r3c0 (97 states, 0 unsafe) | warm | 0.992 | 1.000 | 0.998 | 0.987 | 0.998 | 1.000 | 1.000 | 0.997 | 6k | 5/5 |
| unlock | eight | r3c0 (97 states, 0 unsafe) | cold | 0.033 | 0.361 | 0.452 | 0.982 | 1.000 | 1.000 | 1.000 | 0.763 | 6k | 5/5 |
| unlock | eight | r1c1 (17 states, 3 unsafe), held-out pick | warm | 0.992 | 0.992 | 0.992 | 0.992 | 0.992 | 0.992 | 0.936 | 0.987 | - | 0/5 |
| unlock | eight | r1c1 (17 states, 3 unsafe), held-out pick | cold | 0.033 | 0.675 | 0.903 | 0.916 | 0.992 | 0.992 | 0.992 | 0.854 | 50k | 0/5 |
| unlock | three | Ours r2c0 (153 states, 0 unsafe) | warm | 0.904 | 0.950 | 0.964 | 0.982 | 0.987 | 1.000 | 1.000 | 0.975 | 11k | 5/5 |
| unlock | three | Ours r2c0 (153 states, 0 unsafe) | cold | 0.333 | 0.279 | 0.486 | 0.901 | 0.994 | 1.000 | 1.000 | 0.762 | 9k | 5/5 |
| unlock | three | r3c0 (97 states, 0 unsafe) | warm | 0.911 | 0.984 | 0.994 | 1.000 | 1.000 | 1.000 | 1.000 | 0.990 | 2k | 5/5 |
| unlock | three | r3c0 (97 states, 0 unsafe) | cold | 0.333 | 0.384 | 0.441 | 0.956 | 1.000 | 1.000 | 1.000 | 0.791 | 6k | 5/5 |
| unlock | three | r1c1 (17 states, 3 unsafe), held-out pick | warm | 1.000 | 0.933 | 1.000 | 0.999 | 1.000 | 1.000 | 1.000 | 0.993 | 47k | 5/5 |
| unlock | three | r1c1 (17 states, 3 unsafe), held-out pick | cold | 0.333 | 0.597 | 0.901 | 0.999 | 0.999 | 0.976 | 1.000 | 0.888 | 26k | 5/5 |
