# Taxi: every tabular method on every held-out map

Strict zero-shot: best available abstract action by mean training Q*, random among grouped moves (5 seeds), unseen abstract state fails. Few-shot: start from training values, mean success of 5 seeds; no BFS features in any method.

| op | map | method | zero-shot | coverage | 0k | 2k | 10k | 50k | 50k from scratch |
|---|---|---|---|---|---|---|---|---|---|
| pickup | walls_new_2p | No abstraction | 0.000 | 0.00 | 0.000 | 0.003 | 0.013 | 0.083 | 0.083 |
| pickup | walls_new_2p | D-FOCI | 0.464 | 0.76 | 0.631 | 0.842 | 0.999 | 1.000 | 1.000 |
| pickup | walls_new_2p | PDDL init DBN no refinement | 0.745 | 1.00 | 0.357 | 0.357 | 0.340 | 0.357 | 0.354 |
| pickup | walls_new_2p | PDDL init DBN + refinement | 0.000 | 0.00 | 0.000 | 0.327 | 0.990 | 1.000 | 1.000 |
| pickup | walls_new_2p | Ours | 0.607 | 0.83 | 0.780 | 0.958 | 1.000 | 1.000 | 1.000 |
| pickup | walls_new_2p | D2L k=5, all | 0.218 | 1.00 | 0.218 | 0.205 | 0.217 | 0.221 | 0.237 |
| pickup | walls_new_2p | D2L k=5, greedy | 0.073 | 1.00 | 0.073 | 0.145 | 0.103 | 0.127 | 0.105 |
| pickup | walls_new_2p | D2L k=9, all | 0.031 | 0.09 | 0.133 | 0.147 | 0.184 | 0.295 | 0.243 |
| pickup | walls_new_2p | D2L k=9, greedy | 0.033 | 0.09 | 0.134 | 0.150 | 0.195 | 0.355 | 0.292 |
| pickup | five_2p | No abstraction | 0.000 | 0.00 | 0.000 | 0.004 | 0.023 | 0.109 | 0.109 |
| pickup | five_2p | D-FOCI | 0.039 | 0.04 | 0.118 | 0.376 | 0.997 | 1.000 | 1.000 |
| pickup | five_2p | PDDL init DBN no refinement | 0.064 | 0.16 | 0.118 | 0.261 | 0.253 | 0.261 | 0.276 |
| pickup | five_2p | PDDL init DBN + refinement | 0.000 | 0.00 | 0.000 | 0.308 | 1.000 | 1.000 | 1.000 |
| pickup | five_2p | Ours | 0.303 | 0.68 | 0.553 | 0.697 | 0.995 | 1.000 | 1.000 |
| pickup | five_2p | D2L k=5, all | 0.000 | 0.00 | 0.000 | 0.109 | 0.169 | 0.171 | 0.171 |
| pickup | five_2p | D2L k=5, greedy | 0.075 | 1.00 | 0.075 | 0.078 | 0.092 | 0.088 | 0.107 |
| pickup | five_2p | D2L k=9, all | 0.000 | 0.00 | 0.000 | 0.037 | 0.115 | 0.274 | 0.274 |
| pickup | five_2p | D2L k=9, greedy | 0.000 | 0.00 | 0.000 | 0.044 | 0.125 | 0.333 | 0.333 |
| pickup | four_open_3p | No abstraction | 0.000 | 0.00 | 0.000 | 0.000 | 0.001 | 0.007 | 0.007 |
| pickup | four_open_3p | D-FOCI | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| pickup | four_open_3p | PDDL init DBN no refinement | 0.753 | 1.00 | 0.344 | 0.344 | 0.309 | 0.344 | 0.344 |
| pickup | four_open_3p | PDDL init DBN + refinement | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| pickup | four_open_3p | Ours | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| pickup | four_open_3p | D2L k=5, all | 0.000 | 0.00 | 0.000 | 0.045 | 0.134 | 0.178 | 0.178 |
| pickup | four_open_3p | D2L k=5, greedy | 0.030 | 0.83 | 0.030 | 0.059 | 0.059 | 0.085 | 0.077 |
| pickup | four_open_3p | D2L k=9, all | 0.000 | 0.00 | 0.000 | 0.060 | 0.154 | 0.189 | 0.189 |
| pickup | four_open_3p | D2L k=9, greedy | 0.000 | 0.00 | 0.000 | 0.150 | 0.187 | 0.209 | 0.209 |
| pickup | six_open_2p | No abstraction | 0.000 | 0.00 | 0.000 | 0.001 | 0.009 | 0.029 | 0.029 |
| pickup | six_open_2p | D-FOCI | 0.062 | 0.06 | 0.250 | 0.276 | 0.831 | 1.000 | 1.000 |
| pickup | six_open_2p | PDDL init DBN no refinement | 0.033 | 0.11 | 0.250 | 0.257 | 0.246 | 0.264 | 0.233 |
| pickup | six_open_2p | PDDL init DBN + refinement | 0.000 | 0.00 | 0.000 | 0.151 | 0.749 | 1.000 | 1.000 |
| pickup | six_open_2p | Ours | 1.000 | 1.00 | 1.000 | 1.000 | 0.983 | 1.000 | 1.000 |
| pickup | six_open_2p | D2L k=5, all | 0.000 | 0.00 | 0.000 | 0.123 | 0.194 | 0.217 | 0.217 |
| pickup | six_open_2p | D2L k=5, greedy | 0.043 | 1.00 | 0.043 | 0.134 | 0.097 | 0.115 | 0.097 |
| pickup | six_open_2p | D2L k=9, all | 0.000 | 0.00 | 0.000 | 0.050 | 0.090 | 0.102 | 0.102 |
| pickup | six_open_2p | D2L k=9, greedy | 0.000 | 0.00 | 0.000 | 0.065 | 0.078 | 0.104 | 0.104 |
| pickup | six_walls_2p | No abstraction | 0.000 | 0.00 | 0.000 | 0.003 | 0.011 | 0.047 | 0.047 |
| pickup | six_walls_2p | D-FOCI | 0.033 | 0.04 | 0.250 | 0.273 | 0.877 | 1.000 | 1.000 |
| pickup | six_walls_2p | PDDL init DBN no refinement | 0.044 | 0.12 | 0.250 | 0.295 | 0.253 | 0.275 | 0.320 |
| pickup | six_walls_2p | PDDL init DBN + refinement | 0.000 | 0.00 | 0.000 | 0.177 | 0.832 | 1.000 | 1.000 |
| pickup | six_walls_2p | Ours | 0.250 | 0.70 | 0.633 | 0.703 | 0.835 | 0.993 | 1.000 |
| pickup | six_walls_2p | D2L k=5, all | 0.000 | 0.00 | 0.000 | 0.040 | 0.122 | 0.152 | 0.152 |
| pickup | six_walls_2p | D2L k=5, greedy | 0.055 | 1.00 | 0.055 | 0.089 | 0.106 | 0.107 | 0.067 |
| pickup | six_walls_2p | D2L k=9, all | 0.000 | 0.00 | 0.000 | 0.040 | 0.082 | 0.190 | 0.190 |
| pickup | six_walls_2p | D2L k=9, greedy | 0.000 | 0.00 | 0.000 | 0.033 | 0.081 | 0.221 | 0.221 |
| drop | walls_new_2p | No abstraction | 0.000 | 0.00 | 0.071 | 0.078 | 0.115 | 0.306 | 0.306 |
| drop | walls_new_2p | D-FOCI | 0.464 | 0.76 | 0.524 | 0.929 | 1.000 | 1.000 | 1.000 |
| drop | walls_new_2p | PDDL init DBN no refinement | 0.746 | 1.00 | 0.357 | 0.357 | 0.296 | 0.357 | 0.357 |
| drop | walls_new_2p | PDDL init DBN + refinement | 0.000 | 0.00 | 0.071 | 0.354 | 0.996 | 1.000 | 1.000 |
| drop | walls_new_2p | Ours | 0.536 | 0.72 | 0.536 | 0.951 | 1.000 | 1.000 | 1.000 |
| drop | walls_new_2p | Ours, pruned | 0.607 | 0.83 | 0.607 | 0.961 | 1.000 | 1.000 | 1.000 |
| drop | walls_new_2p | D2L k=5, all | 0.125 | 1.00 | 0.123 | 0.144 | 0.158 | 0.125 | 0.134 |
| drop | walls_new_2p | D2L k=5, greedy | 0.000 | 1.00 | 0.000 | 0.014 | 0.000 | 0.000 | 0.000 |
| drop | walls_new_2p | D2L k=9, all | 0.042 | 0.16 | 0.081 | 0.112 | 0.217 | 0.566 | 0.525 |
| drop | walls_new_2p | D2L k=9, greedy | 0.042 | 0.17 | 0.081 | 0.106 | 0.214 | 0.559 | 0.521 |
| drop | walls_new_2p | D2L Max-SAT, zero / non-zero | 0.445 | 1.00 | 0.546 | 0.633 | 0.868 | 0.994 | 0.980 |
| drop | walls_new_2p | D2L Max-SAT, values | 0.069 | 0.43 | 0.109 | 0.150 | 0.313 | 0.847 | 0.726 |
| drop | five_2p | No abstraction | 0.000 | 0.00 | 0.053 | 0.061 | 0.109 | 0.268 | 0.268 |
| drop | five_2p | D-FOCI | 0.039 | 0.04 | 0.079 | 0.395 | 1.000 | 1.000 | 1.000 |
| drop | five_2p | PDDL init DBN no refinement | 0.063 | 0.16 | 0.145 | 0.239 | 0.268 | 0.250 | 0.263 |
| drop | five_2p | PDDL init DBN + refinement | 0.000 | 0.00 | 0.053 | 0.313 | 1.000 | 1.000 | 1.000 |
| drop | five_2p | Ours | 0.303 | 0.57 | 0.303 | 0.766 | 0.997 | 1.000 | 1.000 |
| drop | five_2p | Ours, pruned | 0.303 | 0.68 | 0.303 | 0.839 | 1.000 | 1.000 | 1.000 |
| drop | five_2p | D2L k=5, all | 0.000 | 0.00 | 0.053 | 0.100 | 0.109 | 0.128 | 0.128 |
| drop | five_2p | D2L k=5, greedy | 0.000 | 1.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| drop | five_2p | D2L k=9, all | 0.000 | 0.00 | 0.053 | 0.085 | 0.209 | 0.459 | 0.459 |
| drop | five_2p | D2L k=9, greedy | 0.000 | 0.00 | 0.053 | 0.085 | 0.203 | 0.453 | 0.453 |
| drop | five_2p | D2L Max-SAT, zero / non-zero | 0.220 | 1.00 | 0.299 | 0.466 | 0.715 | 0.962 | 0.964 |
| drop | five_2p | D2L Max-SAT, values | 0.000 | 0.00 | 0.053 | 0.098 | 0.220 | 0.749 | 0.749 |
| drop | four_open_3p | No abstraction | 0.000 | 0.00 | 0.062 | 0.063 | 0.064 | 0.079 | 0.079 |
| drop | four_open_3p | D-FOCI | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| drop | four_open_3p | PDDL init DBN no refinement | 0.754 | 1.00 | 0.344 | 0.344 | 0.219 | 0.344 | 0.344 |
| drop | four_open_3p | PDDL init DBN + refinement | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| drop | four_open_3p | Ours | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| drop | four_open_3p | Ours, pruned | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| drop | four_open_3p | D2L k=5, all | 0.000 | 0.00 | 0.062 | 0.108 | 0.116 | 0.142 | 0.142 |
| drop | four_open_3p | D2L k=5, greedy | 0.000 | 1.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| drop | four_open_3p | D2L k=9, all | 0.000 | 0.00 | 0.062 | 0.123 | 0.187 | 0.210 | 0.210 |
| drop | four_open_3p | D2L k=9, greedy | 0.000 | 0.00 | 0.062 | 0.124 | 0.184 | 0.211 | 0.211 |
| drop | four_open_3p | D2L Max-SAT, zero / non-zero | 0.365 | 0.89 | 0.460 | 0.852 | 0.975 | 0.999 | 0.999 |
| drop | four_open_3p | D2L Max-SAT, values | 0.000 | 0.00 | 0.062 | 0.133 | 0.515 | 0.987 | 0.987 |
| drop | six_open_2p | No abstraction | 0.000 | 0.00 | 0.028 | 0.029 | 0.043 | 0.170 | 0.170 |
| drop | six_open_2p | D-FOCI | 0.062 | 0.06 | 0.083 | 0.254 | 0.876 | 1.000 | 1.000 |
| drop | six_open_2p | PDDL init DBN no refinement | 0.033 | 0.11 | 0.132 | 0.267 | 0.231 | 0.239 | 0.231 |
| drop | six_open_2p | PDDL init DBN + refinement | 0.000 | 0.00 | 0.028 | 0.194 | 0.782 | 1.000 | 1.000 |
| drop | six_open_2p | Ours | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| drop | six_open_2p | Ours, pruned | 1.000 | 1.00 | 1.000 | 1.000 | 0.978 | 1.000 | 1.000 |
| drop | six_open_2p | D2L k=5, all | 0.000 | 0.00 | 0.028 | 0.137 | 0.172 | 0.153 | 0.153 |
| drop | six_open_2p | D2L k=5, greedy | 0.000 | 1.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| drop | six_open_2p | D2L k=9, all | 0.000 | 0.00 | 0.028 | 0.084 | 0.087 | 0.105 | 0.105 |
| drop | six_open_2p | D2L k=9, greedy | 0.000 | 0.00 | 0.028 | 0.084 | 0.090 | 0.097 | 0.097 |
| drop | six_open_2p | D2L Max-SAT, zero / non-zero | 0.243 | 1.00 | 0.373 | 0.764 | 0.767 | 0.931 | 0.931 |
| drop | six_open_2p | D2L Max-SAT, values | 0.000 | 0.00 | 0.028 | 0.178 | 0.709 | 0.964 | 0.964 |
| drop | six_walls_2p | No abstraction | 0.000 | 0.00 | 0.033 | 0.036 | 0.058 | 0.170 | 0.170 |
| drop | six_walls_2p | D-FOCI | 0.033 | 0.04 | 0.058 | 0.242 | 0.868 | 1.000 | 1.000 |
| drop | six_walls_2p | PDDL init DBN no refinement | 0.043 | 0.12 | 0.142 | 0.267 | 0.288 | 0.280 | 0.275 |
| drop | six_walls_2p | PDDL init DBN + refinement | 0.000 | 0.00 | 0.033 | 0.220 | 0.843 | 1.000 | 1.000 |
| drop | six_walls_2p | Ours | 0.250 | 0.52 | 0.250 | 0.675 | 0.827 | 0.997 | 0.988 |
| drop | six_walls_2p | Ours, pruned | 0.250 | 0.70 | 0.250 | 0.723 | 0.835 | 1.000 | 1.000 |
| drop | six_walls_2p | D2L k=5, all | 0.000 | 0.00 | 0.033 | 0.089 | 0.085 | 0.083 | 0.083 |
| drop | six_walls_2p | D2L k=5, greedy | 0.000 | 1.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| drop | six_walls_2p | D2L k=9, all | 0.000 | 0.00 | 0.033 | 0.048 | 0.135 | 0.304 | 0.304 |
| drop | six_walls_2p | D2L k=9, greedy | 0.000 | 0.00 | 0.033 | 0.048 | 0.134 | 0.306 | 0.306 |
| drop | six_walls_2p | D2L Max-SAT, zero / non-zero | 0.179 | 1.00 | 0.284 | 0.428 | 0.516 | 0.575 | 0.570 |
| drop | six_walls_2p | D2L Max-SAT, values | 0.000 | 0.00 | 0.033 | 0.056 | 0.166 | 0.497 | 0.497 |
