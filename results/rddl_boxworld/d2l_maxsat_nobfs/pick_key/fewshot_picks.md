# Box World pick_key: D2L Max-SAT without BFS features

Protocol of bw_fewshot_picks. 5 seeds.

"settles >= 0.99" = the first checkpoint from which the mean over seeds stays at 0.99 or more to
the end of the run ("-" = never).

| op | test set | abstraction | start | 0k | 1k | 2k | 5k | 10k | 25k | 50k | mean over 0-10k | settles >= 0.99 | seeds at 1.00 at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pick_key | new6 | D2L Max-SAT, zero / non-zero (29 states, 28 unsafe) | warm | 0.387 | 0.407 | 0.454 | 0.506 | 0.573 | 0.726 | 0.903 | 0.497 | - | 0/5 |
| pick_key | new6 | D2L Max-SAT, zero / non-zero (29 states, 28 unsafe) | cold | 0.125 | 0.233 | 0.251 | 0.305 | 0.385 | 0.589 | 0.839 | 0.299 | - | 0/5 |
| pick_key | new6 | D2L Max-SAT, values (3995 states, 128 unsafe) | warm | 0.130 | 0.156 | 0.171 | 0.202 | 0.267 | 0.426 | 0.661 | 0.201 | - | 0/5 |
| pick_key | new6 | D2L Max-SAT, values (3995 states, 128 unsafe) | cold | 0.125 | 0.149 | 0.166 | 0.197 | 0.242 | 0.384 | 0.680 | 0.190 | - | 0/5 |
| pick_key | eight | D2L Max-SAT, zero / non-zero (29 states, 28 unsafe) | warm | 0.239 | 0.231 | 0.235 | 0.254 | 0.304 | 0.403 | 0.508 | 0.262 | - | 0/5 |
| pick_key | eight | D2L Max-SAT, zero / non-zero (29 states, 28 unsafe) | cold | 0.111 | 0.156 | 0.168 | 0.180 | 0.215 | 0.295 | 0.423 | 0.179 | - | 0/5 |
| pick_key | eight | D2L Max-SAT, values (3995 states, 128 unsafe) | warm | 0.111 | 0.117 | 0.113 | 0.128 | 0.140 | 0.185 | 0.235 | 0.124 | - | 0/5 |
| pick_key | eight | D2L Max-SAT, values (3995 states, 128 unsafe) | cold | 0.111 | 0.117 | 0.113 | 0.128 | 0.140 | 0.185 | 0.235 | 0.124 | - | 0/5 |
| pick_key | three | D2L Max-SAT, zero / non-zero (29 states, 28 unsafe) | warm | 0.277 | 0.284 | 0.299 | 0.369 | 0.418 | 0.604 | 0.807 | 0.351 | - | 0/5 |
| pick_key | three | D2L Max-SAT, zero / non-zero (29 states, 28 unsafe) | cold | 0.088 | 0.159 | 0.171 | 0.227 | 0.287 | 0.478 | 0.716 | 0.214 | - | 0/5 |
| pick_key | three | D2L Max-SAT, values (3995 states, 128 unsafe) | warm | 0.088 | 0.092 | 0.102 | 0.127 | 0.164 | 0.279 | 0.427 | 0.127 | - | 0/5 |
| pick_key | three | D2L Max-SAT, values (3995 states, 128 unsafe) | cold | 0.088 | 0.092 | 0.102 | 0.127 | 0.164 | 0.279 | 0.427 | 0.127 | - | 0/5 |
