# Box World pick_key: proposer runs with the no-solving rule

Protocol of bw_fewshot_picks. 5 seeds.

"settles >= 0.99" = the first checkpoint from which the mean over seeds stays at 0.99 or more to
the end of the run ("-" = never).

| op | test set | abstraction | start | 0k | 1k | 2k | 5k | 10k | 25k | 50k | mean over 0-10k | settles >= 0.99 | seeds at 1.00 at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pick_key | new6 | Ours r10c3, old prompt (286 states, 11 unsafe) | warm | 0.920 | 0.971 | 0.966 | 0.987 | 0.987 | 0.989 | 0.992 | 0.977 | 50k | 1/5 |
| pick_key | new6 | Ours r10c3, old prompt (286 states, 11 unsafe) | cold | 0.125 | 0.246 | 0.393 | 0.643 | 0.943 | 0.992 | 0.992 | 0.617 | 44k | 0/5 |
| pick_key | new6 | run0 r3c2 (739 states, 1 unsafe) | warm | 0.932 | 0.949 | 0.946 | 0.963 | 0.977 | 0.994 | 0.998 | 0.961 | 32k | 4/5 |
| pick_key | new6 | run0 r3c2 (739 states, 1 unsafe) | cold | 0.125 | 0.246 | 0.350 | 0.531 | 0.802 | 0.978 | 0.999 | 0.512 | 27k | 4/5 |
| pick_key | new6 | run1 r3c3 (306 states, 10 unsafe) | warm | 0.926 | 0.970 | 0.979 | 0.995 | 0.992 | 0.998 | 1.000 | 0.984 | 4k | 4/5 |
| pick_key | new6 | run1 r3c3 (306 states, 10 unsafe) | cold | 0.125 | 0.290 | 0.373 | 0.640 | 0.899 | 0.998 | 1.000 | 0.592 | 20k | 4/5 |
| pick_key | new6 | run2 r3c0 (298 states, 11 unsafe) | warm | 0.855 | 0.890 | 0.920 | 0.902 | 0.981 | 0.995 | 0.996 | 0.925 | 49k | 2/5 |
| pick_key | new6 | run2 r3c0 (298 states, 11 unsafe) | cold | 0.125 | 0.340 | 0.374 | 0.654 | 0.889 | 1.000 | 0.996 | 0.594 | 46k | 3/5 |
| pick_key | new6 | run3 r2c1 (464 states, 16 unsafe) | warm | 0.953 | 0.972 | 0.985 | 0.996 | 0.995 | 0.999 | 0.998 | 0.988 | 3k | 3/5 |
| pick_key | new6 | run3 r2c1 (464 states, 16 unsafe) | cold | 0.125 | 0.314 | 0.392 | 0.609 | 0.857 | 0.992 | 1.000 | 0.575 | 24k | 5/5 |
| pick_key | new6 | run4 r2c0 (66 states, 8 unsafe) | warm | 0.975 | 0.991 | 0.990 | 0.987 | 0.991 | 0.996 | 0.998 | 0.987 | 29k | 3/5 |
| pick_key | new6 | run4 r2c0 (66 states, 8 unsafe) | cold | 0.125 | 0.684 | 0.824 | 0.956 | 0.991 | 0.999 | 1.000 | 0.849 | 41k | 4/5 |
| pick_key | eight | Ours r10c3, old prompt (286 states, 11 unsafe) | warm | 0.960 | 0.982 | 0.974 | 0.939 | 0.955 | 0.978 | 0.991 | 0.966 | 50k | 0/5 |
| pick_key | eight | Ours r10c3, old prompt (286 states, 11 unsafe) | cold | 0.111 | 0.090 | 0.152 | 0.284 | 0.471 | 0.921 | 0.996 | 0.261 | 42k | 0/5 |
| pick_key | eight | run0 r3c2 (739 states, 1 unsafe) | warm | 0.833 | 0.876 | 0.887 | 0.900 | 0.948 | 0.946 | 0.978 | 0.901 | - | 1/5 |
| pick_key | eight | run0 r3c2 (739 states, 1 unsafe) | cold | 0.111 | 0.104 | 0.144 | 0.255 | 0.345 | 0.717 | 0.968 | 0.228 | - | 0/5 |
| pick_key | eight | run1 r3c3 (306 states, 10 unsafe) | warm | 0.956 | 0.959 | 0.952 | 0.939 | 0.936 | 0.944 | 0.958 | 0.946 | - | 0/5 |
| pick_key | eight | run1 r3c3 (306 states, 10 unsafe) | cold | 0.111 | 0.147 | 0.146 | 0.284 | 0.462 | 0.912 | 0.971 | 0.276 | - | 0/5 |
| pick_key | eight | run2 r3c0 (298 states, 11 unsafe) | warm | 0.889 | 0.898 | 0.859 | 0.790 | 0.674 | 0.563 | 0.706 | 0.788 | - | 0/5 |
| pick_key | eight | run2 r3c0 (298 states, 11 unsafe) | cold | 0.111 | 0.203 | 0.231 | 0.273 | 0.329 | 0.504 | 0.666 | 0.248 | - | 0/5 |
| pick_key | eight | run3 r2c1 (464 states, 16 unsafe) | warm | 0.959 | 0.959 | 0.932 | 0.941 | 0.938 | 0.899 | 0.912 | 0.945 | - | 0/5 |
| pick_key | eight | run3 r2c1 (464 states, 16 unsafe) | cold | 0.111 | 0.106 | 0.138 | 0.246 | 0.456 | 0.806 | 0.958 | 0.258 | - | 0/5 |
| pick_key | eight | run4 r2c0 (66 states, 8 unsafe) | warm | 1.000 | 0.982 | 0.986 | 0.927 | 0.944 | 0.963 | 0.995 | 0.939 | 48k | 3/5 |
| pick_key | eight | run4 r2c0 (66 states, 8 unsafe) | cold | 0.111 | 0.381 | 0.465 | 0.778 | 0.930 | 0.993 | 0.960 | 0.668 | - | 2/5 |
| pick_key | three | Ours r10c3, old prompt (286 states, 11 unsafe) | warm | 0.928 | 0.945 | 0.944 | 0.961 | 0.971 | 0.986 | 0.991 | 0.956 | 50k | 0/5 |
| pick_key | three | Ours r10c3, old prompt (286 states, 11 unsafe) | cold | 0.088 | 0.120 | 0.167 | 0.340 | 0.561 | 0.971 | 0.998 | 0.329 | 39k | 2/5 |
| pick_key | three | run0 r3c2 (739 states, 1 unsafe) | warm | 0.884 | 0.906 | 0.920 | 0.932 | 0.960 | 0.982 | 0.998 | 0.936 | 37k | 3/5 |
| pick_key | three | run0 r3c2 (739 states, 1 unsafe) | cold | 0.088 | 0.117 | 0.145 | 0.225 | 0.369 | 0.809 | 0.995 | 0.220 | 48k | 2/5 |
| pick_key | three | run1 r3c3 (306 states, 10 unsafe) | warm | 0.913 | 0.957 | 0.956 | 0.960 | 0.953 | 0.941 | 0.982 | 0.950 | - | 0/5 |
| pick_key | three | run1 r3c3 (306 states, 10 unsafe) | cold | 0.088 | 0.134 | 0.187 | 0.336 | 0.560 | 0.938 | 0.985 | 0.331 | - | 1/5 |
| pick_key | three | run2 r3c0 (298 states, 11 unsafe) | warm | 0.711 | 0.795 | 0.829 | 0.713 | 0.713 | 0.632 | 0.830 | 0.729 | - | 0/5 |
| pick_key | three | run2 r3c0 (298 states, 11 unsafe) | cold | 0.088 | 0.131 | 0.163 | 0.311 | 0.367 | 0.609 | 0.845 | 0.262 | - | 0/5 |
| pick_key | three | run3 r2c1 (464 states, 16 unsafe) | warm | 0.920 | 0.928 | 0.924 | 0.952 | 0.927 | 0.913 | 0.923 | 0.934 | - | 0/5 |
| pick_key | three | run3 r2c1 (464 states, 16 unsafe) | cold | 0.088 | 0.143 | 0.158 | 0.317 | 0.439 | 0.821 | 0.960 | 0.286 | - | 0/5 |
| pick_key | three | run4 r2c0 (66 states, 8 unsafe) | warm | 1.000 | 0.969 | 0.980 | 0.944 | 0.960 | 0.996 | 0.968 | 0.973 | - | 1/5 |
| pick_key | three | run4 r2c0 (66 states, 8 unsafe) | cold | 0.088 | 0.274 | 0.405 | 0.793 | 0.961 | 0.998 | 1.000 | 0.667 | 44k | 4/5 |
