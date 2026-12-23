# Taxi: every tabular method on every held-out map

Strict zero-shot: best available abstract action by mean training Q*, random among grouped moves (5 seeds), unseen abstract state fails. Few-shot: start from training values, mean success of 5 seeds; no BFS features in any method.

| op | map | method | zero-shot | coverage | 0k | 2k | 10k | 50k | 50k from scratch |
|---|---|---|---|---|---|---|---|---|---|
| pickup | walls_new_2p | No abstraction | 0.000 | 0.00 | 0.000 | 0.003 | 0.013 | 0.083 | 0.083 |
| pickup | walls_new_2p | D-FOCI | 0.464 | 0.76 | 0.631 | 0.842 | 0.999 | 1.000 | 1.000 |
| pickup | walls_new_2p | PDDL init DBN no refinement | 0.745 | 1.00 | 0.357 | 0.357 | 0.340 | 0.357 | 0.354 |
| pickup | walls_new_2p | PDDL init DBN + refinement | 0.000 | 0.00 | 0.000 | 0.327 | 0.990 | 1.000 | 1.000 |
| pickup | walls_new_2p | Ours | 0.607 | 0.83 | 0.780 | 0.958 | 1.000 | 1.000 | 1.000 |
| pickup | walls_new_2p | Ours (smallest safe) | 0.607 | 0.83 | 0.780 | 0.958 | 1.000 | 1.000 | 1.000 |
| pickup | walls_new_2p | Ours (held-out pick) | 0.976 | 1.00 | 0.976 | 0.986 | 0.979 | 0.983 | 0.981 |
| pickup | walls_new_2p | D2L k=5, all | 0.218 | 1.00 | 0.218 | 0.205 | 0.217 | 0.221 | 0.237 |
| pickup | walls_new_2p | D2L k=5, greedy | 0.073 | 1.00 | 0.073 | 0.145 | 0.103 | 0.127 | 0.105 |
| pickup | walls_new_2p | D2L k=9, all | 0.031 | 0.09 | 0.133 | 0.147 | 0.184 | 0.295 | 0.243 |
| pickup | walls_new_2p | D2L k=9, greedy | 0.033 | 0.09 | 0.134 | 0.150 | 0.195 | 0.355 | 0.292 |
| pickup | walls_new_2p | D2L Max-SAT, zero / non-zero | 0.342 | 1.00 | 0.460 | 0.851 | 0.992 | 0.999 | 0.999 |
| pickup | walls_new_2p | D2L Max-SAT, values | 0.054 | 0.33 | 0.080 | 0.307 | 0.748 | 1.000 | 1.000 |
| pickup | walls_new_2p | D2L k=9, greedy, zero / non-zero + change | 0.691 | 1.00 | 0.616 | 0.536 | 0.594 | 0.580 | 0.609 |
| pickup | walls_new_2p | D2L k=5, greedy, zero / non-zero + change | 0.000 | 1.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pickup | walls_new_2p | D2L k=9, Max-SAT, zero / non-zero + change | 0.278 | 1.00 | 0.437 | 0.528 | 0.686 | 0.916 | 0.774 |
| pickup | walls_new_2p | D2L k=5, Max-SAT, zero / non-zero + change | 0.622 | 1.00 | 0.445 | 0.344 | 0.390 | 0.421 | 0.409 |
| pickup | five_2p | No abstraction | 0.000 | 0.00 | 0.000 | 0.004 | 0.023 | 0.109 | 0.109 |
| pickup | five_2p | D-FOCI | 0.039 | 0.04 | 0.118 | 0.376 | 0.997 | 1.000 | 1.000 |
| pickup | five_2p | PDDL init DBN no refinement | 0.064 | 0.16 | 0.118 | 0.261 | 0.253 | 0.261 | 0.276 |
| pickup | five_2p | PDDL init DBN + refinement | 0.000 | 0.00 | 0.000 | 0.308 | 1.000 | 1.000 | 1.000 |
| pickup | five_2p | Ours | 0.303 | 0.68 | 0.553 | 0.697 | 0.995 | 1.000 | 1.000 |
| pickup | five_2p | Ours (smallest safe) | 0.303 | 0.68 | 0.553 | 0.697 | 0.995 | 1.000 | 1.000 |
| pickup | five_2p | Ours (held-out pick) | 0.658 | 1.00 | 0.658 | 0.753 | 0.924 | 0.963 | 0.939 |
| pickup | five_2p | D2L k=5, all | 0.000 | 0.00 | 0.000 | 0.109 | 0.169 | 0.171 | 0.171 |
| pickup | five_2p | D2L k=5, greedy | 0.075 | 1.00 | 0.075 | 0.078 | 0.092 | 0.088 | 0.107 |
| pickup | five_2p | D2L k=9, all | 0.000 | 0.00 | 0.000 | 0.037 | 0.115 | 0.274 | 0.274 |
| pickup | five_2p | D2L k=9, greedy | 0.000 | 0.00 | 0.000 | 0.044 | 0.125 | 0.333 | 0.333 |
| pickup | five_2p | D2L Max-SAT, zero / non-zero | 0.082 | 1.00 | 0.194 | 0.461 | 0.924 | 0.907 | 0.916 |
| pickup | five_2p | D2L Max-SAT, values | 0.000 | 0.00 | 0.000 | 0.153 | 0.586 | 0.941 | 0.938 |
| pickup | five_2p | D2L k=9, greedy, zero / non-zero + change | 0.500 | 1.00 | 0.401 | 0.393 | 0.345 | 0.401 | 0.382 |
| pickup | five_2p | D2L k=5, greedy, zero / non-zero + change | 0.000 | 1.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pickup | five_2p | D2L k=9, Max-SAT, zero / non-zero + change | 0.142 | 1.00 | 0.303 | 0.341 | 0.446 | 0.657 | 0.631 |
| pickup | five_2p | D2L k=5, Max-SAT, zero / non-zero + change | 0.366 | 1.00 | 0.254 | 0.252 | 0.246 | 0.261 | 0.258 |
| pickup | four_open_3p | No abstraction | 0.000 | 0.00 | 0.000 | 0.000 | 0.001 | 0.007 | 0.007 |
| pickup | four_open_3p | D-FOCI | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| pickup | four_open_3p | PDDL init DBN no refinement | 0.753 | 1.00 | 0.344 | 0.344 | 0.309 | 0.344 | 0.344 |
| pickup | four_open_3p | PDDL init DBN + refinement | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| pickup | four_open_3p | Ours | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| pickup | four_open_3p | Ours (smallest safe) | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| pickup | four_open_3p | Ours (held-out pick) | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| pickup | four_open_3p | D2L k=5, all | 0.000 | 0.00 | 0.000 | 0.045 | 0.134 | 0.178 | 0.178 |
| pickup | four_open_3p | D2L k=5, greedy | 0.030 | 0.83 | 0.030 | 0.059 | 0.059 | 0.085 | 0.077 |
| pickup | four_open_3p | D2L k=9, all | 0.000 | 0.00 | 0.000 | 0.060 | 0.154 | 0.189 | 0.189 |
| pickup | four_open_3p | D2L k=9, greedy | 0.000 | 0.00 | 0.000 | 0.150 | 0.187 | 0.209 | 0.209 |
| pickup | four_open_3p | D2L Max-SAT, zero / non-zero | 0.516 | 0.95 | 0.586 | 0.859 | 0.927 | 0.928 | 0.923 |
| pickup | four_open_3p | D2L Max-SAT, values | 0.000 | 0.00 | 0.000 | 0.687 | 0.961 | 0.961 | 0.961 |
| pickup | four_open_3p | D2L k=9, greedy, zero / non-zero + change | 0.750 | 1.00 | 0.562 | 0.569 | 0.606 | 0.562 | 0.631 |
| pickup | four_open_3p | D2L k=5, greedy, zero / non-zero + change | 0.000 | 1.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pickup | four_open_3p | D2L k=9, Max-SAT, zero / non-zero + change | 0.237 | 0.95 | 0.347 | 0.515 | 0.681 | 0.747 | 0.760 |
| pickup | four_open_3p | D2L k=5, Max-SAT, zero / non-zero + change | 0.543 | 1.00 | 0.402 | 0.366 | 0.384 | 0.365 | 0.380 |
| pickup | six_open_2p | No abstraction | 0.000 | 0.00 | 0.000 | 0.001 | 0.009 | 0.029 | 0.029 |
| pickup | six_open_2p | D-FOCI | 0.062 | 0.06 | 0.250 | 0.276 | 0.831 | 1.000 | 1.000 |
| pickup | six_open_2p | PDDL init DBN no refinement | 0.033 | 0.11 | 0.250 | 0.257 | 0.246 | 0.264 | 0.233 |
| pickup | six_open_2p | PDDL init DBN + refinement | 0.000 | 0.00 | 0.000 | 0.151 | 0.749 | 1.000 | 1.000 |
| pickup | six_open_2p | Ours | 1.000 | 1.00 | 1.000 | 1.000 | 0.983 | 1.000 | 1.000 |
| pickup | six_open_2p | Ours (smallest safe) | 1.000 | 1.00 | 1.000 | 1.000 | 0.983 | 1.000 | 1.000 |
| pickup | six_open_2p | Ours (held-out pick) | 1.000 | 1.00 | 1.000 | 0.978 | 1.000 | 1.000 | 1.000 |
| pickup | six_open_2p | D2L k=5, all | 0.000 | 0.00 | 0.000 | 0.123 | 0.194 | 0.217 | 0.217 |
| pickup | six_open_2p | D2L k=5, greedy | 0.043 | 1.00 | 0.043 | 0.134 | 0.097 | 0.115 | 0.097 |
| pickup | six_open_2p | D2L k=9, all | 0.000 | 0.00 | 0.000 | 0.050 | 0.090 | 0.102 | 0.102 |
| pickup | six_open_2p | D2L k=9, greedy | 0.000 | 0.00 | 0.000 | 0.065 | 0.078 | 0.104 | 0.104 |
| pickup | six_open_2p | D2L Max-SAT, zero / non-zero | 0.139 | 1.00 | 0.208 | 0.649 | 0.838 | 0.840 | 0.835 |
| pickup | six_open_2p | D2L Max-SAT, values | 0.000 | 0.00 | 0.000 | 0.536 | 1.000 | 1.000 | 1.000 |
| pickup | six_open_2p | D2L k=9, greedy, zero / non-zero + change | 0.250 | 1.00 | 0.250 | 0.317 | 0.325 | 0.369 | 0.379 |
| pickup | six_open_2p | D2L k=5, greedy, zero / non-zero + change | 0.000 | 1.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pickup | six_open_2p | D2L k=9, Max-SAT, zero / non-zero + change | 0.069 | 1.00 | 0.245 | 0.344 | 0.687 | 0.976 | 0.980 |
| pickup | six_open_2p | D2L k=5, Max-SAT, zero / non-zero + change | 0.523 | 1.00 | 0.354 | 0.299 | 0.329 | 0.330 | 0.324 |
| pickup | six_walls_2p | No abstraction | 0.000 | 0.00 | 0.000 | 0.003 | 0.011 | 0.047 | 0.047 |
| pickup | six_walls_2p | D-FOCI | 0.033 | 0.04 | 0.250 | 0.273 | 0.877 | 1.000 | 1.000 |
| pickup | six_walls_2p | PDDL init DBN no refinement | 0.044 | 0.12 | 0.250 | 0.295 | 0.253 | 0.275 | 0.320 |
| pickup | six_walls_2p | PDDL init DBN + refinement | 0.000 | 0.00 | 0.000 | 0.177 | 0.832 | 1.000 | 1.000 |
| pickup | six_walls_2p | Ours | 0.250 | 0.70 | 0.633 | 0.703 | 0.835 | 0.993 | 1.000 |
| pickup | six_walls_2p | Ours (smallest safe) | 0.250 | 0.70 | 0.633 | 0.703 | 0.835 | 0.993 | 1.000 |
| pickup | six_walls_2p | Ours (held-out pick) | 0.808 | 1.00 | 0.808 | 0.563 | 0.655 | 0.838 | 0.783 |
| pickup | six_walls_2p | D2L k=5, all | 0.000 | 0.00 | 0.000 | 0.040 | 0.122 | 0.152 | 0.152 |
| pickup | six_walls_2p | D2L k=5, greedy | 0.055 | 1.00 | 0.055 | 0.089 | 0.106 | 0.107 | 0.067 |
| pickup | six_walls_2p | D2L k=9, all | 0.000 | 0.00 | 0.000 | 0.040 | 0.082 | 0.190 | 0.190 |
| pickup | six_walls_2p | D2L k=9, greedy | 0.000 | 0.00 | 0.000 | 0.033 | 0.081 | 0.221 | 0.221 |
| pickup | six_walls_2p | D2L Max-SAT, zero / non-zero | 0.118 | 0.99 | 0.215 | 0.336 | 0.522 | 0.662 | 0.698 |
| pickup | six_walls_2p | D2L Max-SAT, values | 0.000 | 0.00 | 0.000 | 0.070 | 0.336 | 0.989 | 0.989 |
| pickup | six_walls_2p | D2L k=9, greedy, zero / non-zero + change | 0.327 | 1.00 | 0.229 | 0.303 | 0.336 | 0.320 | 0.344 |
| pickup | six_walls_2p | D2L k=5, greedy, zero / non-zero + change | 0.000 | 1.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pickup | six_walls_2p | D2L k=9, Max-SAT, zero / non-zero + change | 0.092 | 1.00 | 0.198 | 0.241 | 0.295 | 0.488 | 0.452 |
| pickup | six_walls_2p | D2L k=5, Max-SAT, zero / non-zero + change | 0.486 | 1.00 | 0.315 | 0.272 | 0.290 | 0.315 | 0.301 |
| drop | walls_new_2p | No abstraction | 0.000 | 0.00 | 0.071 | 0.078 | 0.115 | 0.306 | 0.306 |
| drop | walls_new_2p | D-FOCI | 0.464 | 0.76 | 0.524 | 0.929 | 1.000 | 1.000 | 1.000 |
| drop | walls_new_2p | PDDL init DBN no refinement | 0.746 | 1.00 | 0.357 | 0.357 | 0.296 | 0.357 | 0.357 |
| drop | walls_new_2p | PDDL init DBN + refinement | 0.000 | 0.00 | 0.071 | 0.354 | 0.996 | 1.000 | 1.000 |
| drop | walls_new_2p | Ours | 0.536 | 0.72 | 0.536 | 0.951 | 1.000 | 1.000 | 1.000 |
| drop | walls_new_2p | Ours, pruned | 0.607 | 0.83 | 0.607 | 0.961 | 1.000 | 1.000 | 1.000 |
| drop | walls_new_2p | Ours (smallest safe) | 0.774 | 0.85 | 0.774 | 0.990 | 1.000 | 1.000 | 1.000 |
| drop | walls_new_2p | Ours (held-out pick) | 0.946 | 1.00 | 0.946 | 1.000 | 1.000 | 1.000 | 1.000 |
| drop | walls_new_2p | D2L k=5, all | 0.125 | 1.00 | 0.123 | 0.144 | 0.158 | 0.125 | 0.134 |
| drop | walls_new_2p | D2L k=5, greedy | 0.000 | 1.00 | 0.000 | 0.014 | 0.000 | 0.000 | 0.000 |
| drop | walls_new_2p | D2L k=9, all | 0.042 | 0.16 | 0.081 | 0.112 | 0.217 | 0.566 | 0.525 |
| drop | walls_new_2p | D2L k=9, greedy | 0.042 | 0.17 | 0.081 | 0.106 | 0.214 | 0.559 | 0.521 |
| drop | walls_new_2p | D2L Max-SAT, zero / non-zero | 0.367 | 1.00 | 0.399 | 0.724 | 0.916 | 0.996 | 0.990 |
| drop | walls_new_2p | D2L Max-SAT, values | 0.055 | 0.44 | 0.118 | 0.171 | 0.342 | 0.885 | 0.852 |
| drop | walls_new_2p | D2L k=9, greedy, zero / non-zero + change | 0.687 | 1.00 | 0.570 | 0.576 | 0.592 | 0.587 | 0.565 |
| drop | walls_new_2p | D2L k=5, greedy, zero / non-zero + change | 0.000 | 1.00 | 0.000 | 0.014 | 0.000 | 0.014 | 0.000 |
| drop | walls_new_2p | D2L k=9, Max-SAT, zero / non-zero + change | 0.331 | 1.00 | 0.432 | 0.547 | 0.733 | 0.922 | 0.888 |
| drop | walls_new_2p | D2L k=5, Max-SAT, zero / non-zero + change | 0.453 | 1.00 | 0.392 | 0.320 | 0.318 | 0.341 | 0.338 |
| drop | five_2p | No abstraction | 0.000 | 0.00 | 0.053 | 0.061 | 0.109 | 0.268 | 0.268 |
| drop | five_2p | D-FOCI | 0.039 | 0.04 | 0.079 | 0.395 | 1.000 | 1.000 | 1.000 |
| drop | five_2p | PDDL init DBN no refinement | 0.063 | 0.16 | 0.145 | 0.239 | 0.268 | 0.250 | 0.263 |
| drop | five_2p | PDDL init DBN + refinement | 0.000 | 0.00 | 0.053 | 0.313 | 1.000 | 1.000 | 1.000 |
| drop | five_2p | Ours | 0.303 | 0.57 | 0.303 | 0.766 | 0.997 | 1.000 | 1.000 |
| drop | five_2p | Ours, pruned | 0.303 | 0.68 | 0.303 | 0.839 | 1.000 | 1.000 | 1.000 |
| drop | five_2p | Ours (smallest safe) | 0.434 | 0.64 | 0.434 | 0.753 | 0.884 | 0.895 | 0.895 |
| drop | five_2p | Ours (held-out pick) | 0.816 | 1.00 | 0.816 | 0.811 | 0.789 | 0.821 | 0.832 |
| drop | five_2p | D2L k=5, all | 0.000 | 0.00 | 0.053 | 0.100 | 0.109 | 0.128 | 0.128 |
| drop | five_2p | D2L k=5, greedy | 0.000 | 1.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| drop | five_2p | D2L k=9, all | 0.000 | 0.00 | 0.053 | 0.085 | 0.209 | 0.459 | 0.459 |
| drop | five_2p | D2L k=9, greedy | 0.000 | 0.00 | 0.053 | 0.085 | 0.203 | 0.453 | 0.453 |
| drop | five_2p | D2L Max-SAT, zero / non-zero | 0.066 | 1.00 | 0.137 | 0.306 | 0.692 | 0.982 | 0.990 |
| drop | five_2p | D2L Max-SAT, values | 0.000 | 0.00 | 0.053 | 0.085 | 0.223 | 0.884 | 0.884 |
| drop | five_2p | D2L k=9, greedy, zero / non-zero + change | 0.526 | 1.00 | 0.368 | 0.358 | 0.333 | 0.344 | 0.342 |
| drop | five_2p | D2L k=5, greedy, zero / non-zero + change | 0.000 | 1.00 | 0.000 | 0.000 | 0.005 | 0.000 | 0.000 |
| drop | five_2p | D2L k=9, Max-SAT, zero / non-zero + change | 0.160 | 1.00 | 0.246 | 0.424 | 0.511 | 0.618 | 0.636 |
| drop | five_2p | D2L k=5, Max-SAT, zero / non-zero + change | 0.383 | 1.00 | 0.252 | 0.233 | 0.251 | 0.215 | 0.238 |
| drop | four_open_3p | No abstraction | 0.000 | 0.00 | 0.062 | 0.063 | 0.064 | 0.079 | 0.079 |
| drop | four_open_3p | D-FOCI | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| drop | four_open_3p | PDDL init DBN no refinement | 0.754 | 1.00 | 0.344 | 0.344 | 0.219 | 0.344 | 0.344 |
| drop | four_open_3p | PDDL init DBN + refinement | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| drop | four_open_3p | Ours | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| drop | four_open_3p | Ours, pruned | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| drop | four_open_3p | Ours (smallest safe) | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| drop | four_open_3p | Ours (held-out pick) | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| drop | four_open_3p | D2L k=5, all | 0.000 | 0.00 | 0.062 | 0.108 | 0.116 | 0.142 | 0.142 |
| drop | four_open_3p | D2L k=5, greedy | 0.000 | 1.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| drop | four_open_3p | D2L k=9, all | 0.000 | 0.00 | 0.062 | 0.123 | 0.187 | 0.210 | 0.210 |
| drop | four_open_3p | D2L k=9, greedy | 0.000 | 0.00 | 0.062 | 0.124 | 0.184 | 0.211 | 0.211 |
| drop | four_open_3p | D2L Max-SAT, zero / non-zero | 0.372 | 0.88 | 0.476 | 0.816 | 0.960 | 0.999 | 1.000 |
| drop | four_open_3p | D2L Max-SAT, values | 0.000 | 0.02 | 0.066 | 0.130 | 0.416 | 0.973 | 0.974 |
| drop | four_open_3p | D2L k=9, greedy, zero / non-zero + change | 0.874 | 1.00 | 0.653 | 0.713 | 0.662 | 0.656 | 0.669 |
| drop | four_open_3p | D2L k=5, greedy, zero / non-zero + change | 0.000 | 1.00 | 0.000 | 0.000 | 0.000 | 0.013 | 0.000 |
| drop | four_open_3p | D2L k=9, Max-SAT, zero / non-zero + change | 0.112 | 0.71 | 0.184 | 0.355 | 0.526 | 0.626 | 0.611 |
| drop | four_open_3p | D2L k=5, Max-SAT, zero / non-zero + change | 0.222 | 0.96 | 0.291 | 0.286 | 0.296 | 0.297 | 0.295 |
| drop | six_open_2p | No abstraction | 0.000 | 0.00 | 0.028 | 0.029 | 0.043 | 0.170 | 0.170 |
| drop | six_open_2p | D-FOCI | 0.062 | 0.06 | 0.083 | 0.254 | 0.876 | 1.000 | 1.000 |
| drop | six_open_2p | PDDL init DBN no refinement | 0.033 | 0.11 | 0.132 | 0.267 | 0.231 | 0.239 | 0.231 |
| drop | six_open_2p | PDDL init DBN + refinement | 0.000 | 0.00 | 0.028 | 0.194 | 0.782 | 1.000 | 1.000 |
| drop | six_open_2p | Ours | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| drop | six_open_2p | Ours, pruned | 1.000 | 1.00 | 1.000 | 1.000 | 0.978 | 1.000 | 1.000 |
| drop | six_open_2p | Ours (smallest safe) | 1.000 | 1.00 | 1.000 | 0.986 | 0.993 | 1.000 | 1.000 |
| drop | six_open_2p | Ours (held-out pick) | 1.000 | 1.00 | 1.000 | 0.924 | 1.000 | 1.000 | 1.000 |
| drop | six_open_2p | D2L k=5, all | 0.000 | 0.00 | 0.028 | 0.137 | 0.172 | 0.153 | 0.153 |
| drop | six_open_2p | D2L k=5, greedy | 0.000 | 1.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| drop | six_open_2p | D2L k=9, all | 0.000 | 0.00 | 0.028 | 0.084 | 0.087 | 0.105 | 0.105 |
| drop | six_open_2p | D2L k=9, greedy | 0.000 | 0.00 | 0.028 | 0.084 | 0.090 | 0.097 | 0.097 |
| drop | six_open_2p | D2L Max-SAT, zero / non-zero | 0.215 | 1.00 | 0.488 | 0.737 | 0.714 | 0.868 | 0.886 |
| drop | six_open_2p | D2L Max-SAT, values | 0.000 | 0.00 | 0.028 | 0.135 | 0.720 | 0.960 | 0.960 |
| drop | six_open_2p | D2L k=9, greedy, zero / non-zero + change | 0.308 | 1.00 | 0.312 | 0.355 | 0.384 | 0.351 | 0.335 |
| drop | six_open_2p | D2L k=5, greedy, zero / non-zero + change | 0.000 | 1.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| drop | six_open_2p | D2L k=9, Max-SAT, zero / non-zero + change | 0.042 | 1.00 | 0.111 | 0.397 | 0.483 | 0.661 | 0.705 |
| drop | six_open_2p | D2L k=5, Max-SAT, zero / non-zero + change | 0.102 | 1.00 | 0.099 | 0.151 | 0.148 | 0.156 | 0.164 |
| drop | six_walls_2p | No abstraction | 0.000 | 0.00 | 0.033 | 0.036 | 0.058 | 0.170 | 0.170 |
| drop | six_walls_2p | D-FOCI | 0.033 | 0.04 | 0.058 | 0.242 | 0.868 | 1.000 | 1.000 |
| drop | six_walls_2p | PDDL init DBN no refinement | 0.043 | 0.12 | 0.142 | 0.267 | 0.288 | 0.280 | 0.275 |
| drop | six_walls_2p | PDDL init DBN + refinement | 0.000 | 0.00 | 0.033 | 0.220 | 0.843 | 1.000 | 1.000 |
| drop | six_walls_2p | Ours | 0.250 | 0.52 | 0.250 | 0.675 | 0.827 | 0.997 | 0.988 |
| drop | six_walls_2p | Ours, pruned | 0.250 | 0.70 | 0.250 | 0.723 | 0.835 | 1.000 | 1.000 |
| drop | six_walls_2p | Ours (smallest safe) | 0.617 | 0.72 | 0.617 | 0.707 | 0.742 | 0.945 | 1.000 |
| drop | six_walls_2p | Ours (held-out pick) | 0.883 | 1.00 | 0.900 | 0.828 | 0.948 | 0.997 | 1.000 |
| drop | six_walls_2p | D2L k=5, all | 0.000 | 0.00 | 0.033 | 0.089 | 0.085 | 0.083 | 0.083 |
| drop | six_walls_2p | D2L k=5, greedy | 0.000 | 1.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| drop | six_walls_2p | D2L k=9, all | 0.000 | 0.00 | 0.033 | 0.048 | 0.135 | 0.304 | 0.304 |
| drop | six_walls_2p | D2L k=9, greedy | 0.000 | 0.00 | 0.033 | 0.048 | 0.134 | 0.306 | 0.306 |
| drop | six_walls_2p | D2L Max-SAT, zero / non-zero | 0.216 | 1.00 | 0.259 | 0.401 | 0.502 | 0.550 | 0.570 |
| drop | six_walls_2p | D2L Max-SAT, values | 0.000 | 0.00 | 0.033 | 0.043 | 0.154 | 0.509 | 0.509 |
| drop | six_walls_2p | D2L k=9, greedy, zero / non-zero + change | 0.254 | 0.99 | 0.199 | 0.258 | 0.294 | 0.284 | 0.284 |
| drop | six_walls_2p | D2L k=5, greedy, zero / non-zero + change | 0.000 | 1.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.007 |
| drop | six_walls_2p | D2L k=9, Max-SAT, zero / non-zero + change | 0.096 | 1.00 | 0.179 | 0.248 | 0.348 | 0.415 | 0.419 |
| drop | six_walls_2p | D2L k=5, Max-SAT, zero / non-zero + change | 0.314 | 1.00 | 0.216 | 0.206 | 0.196 | 0.209 | 0.197 |
