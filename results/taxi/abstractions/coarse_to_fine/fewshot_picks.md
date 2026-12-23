# Taxi pickup: refining the coarse r1c3

Protocol of taxi_fewshot_picks; variants in reprel/rddl/taxi_coarse_to_fine.py. 5 seeds.

"settles >= 0.99" = the first checkpoint from which the mean over seeds stays at 0.99 or more to
the end of the run ("-" = never).

| op | test set | abstraction | start | 0k | 1k | 2k | 5k | 10k | 25k | 50k | mean over 0-10k | settles >= 0.99 | seeds at 1.00 at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pickup | walls_new_2p | Ours (119 states, 0 unsafe) | warm | 0.780 | 0.864 | 0.958 | 1.000 | 1.000 | 1.000 | 1.000 | 0.961 | 4k | 5/5 |
| pickup | walls_new_2p | Ours (119 states, 0 unsafe) | cold | 0.000 | 0.468 | 0.685 | 0.995 | 1.000 | 1.000 | 1.000 | 0.814 | 5k | 5/5 |
| pickup | walls_new_2p | r1c3 (21 states, 10 unsafe) | warm | 0.929 | 0.698 | 0.545 | 0.605 | 0.692 | 0.815 | 0.789 | 0.710 | - | 0/5 |
| pickup | walls_new_2p | r1c3 (21 states, 10 unsafe) | cold | 0.000 | 0.199 | 0.469 | 0.662 | 0.790 | 0.854 | 0.757 | 0.573 | - | 0/5 |
| pickup | walls_new_2p | A (32 states, 0 unsafe) | warm | 1.000 | 0.925 | 0.896 | 0.925 | 0.993 | 0.965 | 0.942 | 0.963 | - | 3/5 |
| pickup | walls_new_2p | A (32 states, 0 unsafe) | cold | 0.000 | 0.198 | 0.437 | 0.832 | 0.957 | 0.949 | 1.000 | 0.713 | 34k | 5/5 |
| pickup | walls_new_2p | B: r1c3 + online splits | warm | 0.929 | 0.698 | 0.649 | 0.843 | 0.987 | 0.998 | 0.995 | 0.855 | 11k | 4/5 |
| pickup | walls_new_2p | B: r1c3 + online splits | cold | 0.000 | 0.199 | 0.450 | 0.845 | 0.974 | 1.000 | 0.989 | 0.694 | - | 4/5 |
| pickup | walls_new_2p | A + online splits | warm | 1.000 | 0.925 | 0.935 | 0.901 | 0.992 | 0.995 | 1.000 | 0.954 | 34k | 5/5 |
| pickup | walls_new_2p | A + online splits | cold | 0.000 | 0.198 | 0.475 | 0.898 | 0.998 | 1.000 | 1.000 | 0.723 | 9k | 5/5 |
| pickup | five_2p | Ours (119 states, 0 unsafe) | warm | 0.553 | 0.574 | 0.697 | 0.979 | 0.995 | 1.000 | 1.000 | 0.877 | 8k | 5/5 |
| pickup | five_2p | Ours (119 states, 0 unsafe) | cold | 0.000 | 0.295 | 0.426 | 0.921 | 1.000 | 1.000 | 1.000 | 0.730 | 7k | 5/5 |
| pickup | five_2p | r1c3 (21 states, 10 unsafe) | warm | 0.684 | 0.624 | 0.587 | 0.524 | 0.645 | 0.666 | 0.718 | 0.601 | - | 0/5 |
| pickup | five_2p | r1c3 (21 states, 10 unsafe) | cold | 0.000 | 0.142 | 0.392 | 0.529 | 0.676 | 0.632 | 0.703 | 0.483 | - | 0/5 |
| pickup | five_2p | A (32 states, 0 unsafe) | warm | 0.553 | 0.629 | 0.576 | 0.653 | 0.755 | 0.903 | 0.850 | 0.665 | - | 0/5 |
| pickup | five_2p | A (32 states, 0 unsafe) | cold | 0.000 | 0.113 | 0.339 | 0.568 | 0.761 | 0.845 | 0.855 | 0.492 | - | 0/5 |
| pickup | five_2p | B: r1c3 + online splits | warm | 0.684 | 0.624 | 0.616 | 0.758 | 0.939 | 1.000 | 1.000 | 0.768 | 45k | 5/5 |
| pickup | five_2p | B: r1c3 + online splits | cold | 0.000 | 0.142 | 0.405 | 0.716 | 0.934 | 1.000 | 0.989 | 0.602 | - | 3/5 |
| pickup | five_2p | A + online splits | warm | 0.553 | 0.629 | 0.616 | 0.842 | 0.879 | 1.000 | 1.000 | 0.755 | 44k | 5/5 |
| pickup | five_2p | A + online splits | cold | 0.000 | 0.113 | 0.255 | 0.587 | 0.913 | 0.979 | 1.000 | 0.543 | 49k | 5/5 |
| pickup | six_walls_2p | Ours (119 states, 0 unsafe) | warm | 0.633 | 0.638 | 0.703 | 0.705 | 0.835 | 0.987 | 0.993 | 0.724 | 46k | 3/5 |
| pickup | six_walls_2p | Ours (119 states, 0 unsafe) | cold | 0.000 | 0.158 | 0.243 | 0.430 | 0.770 | 1.000 | 1.000 | 0.419 | 20k | 5/5 |
| pickup | six_walls_2p | r1c3 (21 states, 10 unsafe) | warm | 0.975 | 0.545 | 0.427 | 0.365 | 0.580 | 0.900 | 0.907 | 0.505 | - | 1/5 |
| pickup | six_walls_2p | r1c3 (21 states, 10 unsafe) | cold | 0.000 | 0.110 | 0.248 | 0.487 | 0.692 | 0.947 | 0.868 | 0.448 | - | 0/5 |
| pickup | six_walls_2p | A (32 states, 0 unsafe) | warm | 0.783 | 0.517 | 0.452 | 0.592 | 0.483 | 0.885 | 0.930 | 0.532 | - | 1/5 |
| pickup | six_walls_2p | A (32 states, 0 unsafe) | cold | 0.000 | 0.068 | 0.127 | 0.317 | 0.642 | 0.920 | 0.912 | 0.333 | - | 0/5 |
| pickup | six_walls_2p | B: r1c3 + online splits | warm | 0.975 | 0.545 | 0.395 | 0.458 | 0.743 | 0.925 | 0.995 | 0.570 | 46k | 4/5 |
| pickup | six_walls_2p | B: r1c3 + online splits | cold | 0.000 | 0.110 | 0.202 | 0.513 | 0.717 | 0.957 | 1.000 | 0.437 | 49k | 5/5 |
| pickup | six_walls_2p | A + online splits | warm | 0.783 | 0.517 | 0.477 | 0.597 | 0.755 | 0.997 | 0.977 | 0.628 | - | 2/5 |
| pickup | six_walls_2p | A + online splits | cold | 0.000 | 0.068 | 0.140 | 0.335 | 0.777 | 0.997 | 0.985 | 0.347 | - | 3/5 |
