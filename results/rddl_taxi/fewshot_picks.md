# Taxi few-shot of the picked candidates

Tabular Q-learning as taxi_fewshot (alpha 0.1, epsilon 0.1, 50-step episodes), success over every start state, greedy ties: first in order. Warm = mean training Q*, unseen pairs at the mean training value; cold = every pair at that value. 5 seeds.

"settles >= 0.99" = the first checkpoint from which the mean over seeds stays at 0.99 or more to
the end of the run ("-" = never).

| op | test set | abstraction | start | 0k | 1k | 2k | 5k | 10k | 25k | 50k | mean over 0-10k | settles >= 0.99 | seeds at 1.00 at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pickup | walls_new_2p | Ours r2c0 (119 states, 0 unsafe) | warm | 0.780 | 0.864 | 0.958 | 1.000 | 1.000 | 1.000 | 1.000 | 0.961 | 4k | 5/5 |
| pickup | walls_new_2p | Ours r2c0 (119 states, 0 unsafe) | cold | 0.000 | 0.468 | 0.685 | 0.995 | 1.000 | 1.000 | 1.000 | 0.814 | 5k | 5/5 |
| pickup | walls_new_2p | r1c3 (21 states, 10 unsafe), held-out pick | warm | 0.929 | 0.698 | 0.545 | 0.605 | 0.692 | 0.815 | 0.789 | 0.710 | - | 0/5 |
| pickup | walls_new_2p | r1c3 (21 states, 10 unsafe), held-out pick | cold | 0.000 | 0.199 | 0.469 | 0.662 | 0.790 | 0.854 | 0.757 | 0.573 | - | 0/5 |
| pickup | walls_new_2p | r1c2 (25 states, 14 unsafe), held-out pick, shared rule | warm | 0.976 | 0.971 | 0.986 | 0.988 | 0.979 | 0.967 | 0.983 | 0.981 | - | 3/5 |
| pickup | walls_new_2p | r1c2 (25 states, 14 unsafe), held-out pick, shared rule | cold | 0.000 | 0.254 | 0.710 | 0.949 | 0.981 | 0.979 | 0.981 | 0.772 | - | 1/5 |
| pickup | walls_new_2p | r1c0 (9 states, 8 unsafe) | warm | 0.887 | 0.839 | 0.801 | 0.794 | 0.762 | 0.835 | 0.921 | 0.808 | - | 0/5 |
| pickup | walls_new_2p | r1c0 (9 states, 8 unsafe) | cold | 0.000 | 0.518 | 0.739 | 0.769 | 0.855 | 0.818 | 0.908 | 0.715 | - | 0/5 |
| pickup | walls_new_2p, layouts w3+w4 only | Ours r2c0 (119 states, 0 unsafe) | warm | 0.777 | 0.918 | 0.977 | 1.000 | 1.000 | 1.000 | 1.000 | 0.970 | 3k | 5/5 |
| pickup | walls_new_2p, layouts w3+w4 only | Ours r2c0 (119 states, 0 unsafe) | cold | 0.000 | 0.598 | 0.864 | 0.998 | 1.000 | 1.000 | 1.000 | 0.852 | 5k | 5/5 |
| pickup | walls_new_2p, layouts w3+w4 only | r1c3 (21 states, 10 unsafe), held-out pick | warm | 0.964 | 0.971 | 1.000 | 0.989 | 0.989 | 1.000 | 1.000 | 0.989 | 43k | 5/5 |
| pickup | walls_new_2p, layouts w3+w4 only | r1c3 (21 states, 10 unsafe), held-out pick | cold | 0.000 | 0.241 | 0.639 | 0.973 | 1.000 | 1.000 | 1.000 | 0.781 | 49k | 5/5 |
| pickup | walls_new_2p, layouts w3+w4 only | r1c2 (25 states, 14 unsafe), held-out pick, shared rule | warm | 1.000 | 1.000 | 0.982 | 0.993 | 0.975 | 0.979 | 0.982 | 0.988 | - | 2/5 |
| pickup | walls_new_2p, layouts w3+w4 only | r1c2 (25 states, 14 unsafe), held-out pick, shared rule | cold | 0.000 | 0.359 | 0.804 | 0.993 | 0.971 | 0.993 | 1.000 | 0.822 | 50k | 5/5 |
| pickup | walls_new_2p, layouts w3+w4 only | r1c0 (9 states, 8 unsafe) | warm | 0.946 | 0.961 | 0.964 | 0.979 | 0.971 | 0.979 | 0.963 | 0.966 | - | 1/5 |
| pickup | walls_new_2p, layouts w3+w4 only | r1c0 (9 states, 8 unsafe) | cold | 0.000 | 0.470 | 0.907 | 0.975 | 0.993 | 0.941 | 0.971 | 0.837 | - | 1/5 |
| pickup | five_2p | Ours r2c0 (119 states, 0 unsafe) | warm | 0.553 | 0.574 | 0.697 | 0.979 | 0.995 | 1.000 | 1.000 | 0.877 | 8k | 5/5 |
| pickup | five_2p | Ours r2c0 (119 states, 0 unsafe) | cold | 0.000 | 0.295 | 0.426 | 0.921 | 1.000 | 1.000 | 1.000 | 0.730 | 7k | 5/5 |
| pickup | five_2p | r1c3 (21 states, 10 unsafe), held-out pick | warm | 0.684 | 0.624 | 0.587 | 0.524 | 0.645 | 0.666 | 0.718 | 0.601 | - | 0/5 |
| pickup | five_2p | r1c3 (21 states, 10 unsafe), held-out pick | cold | 0.000 | 0.142 | 0.392 | 0.529 | 0.676 | 0.632 | 0.703 | 0.483 | - | 0/5 |
| pickup | five_2p | r1c2 (25 states, 14 unsafe), held-out pick, shared rule | warm | 0.658 | 0.874 | 0.753 | 0.761 | 0.924 | 0.953 | 0.963 | 0.790 | - | 3/5 |
| pickup | five_2p | r1c2 (25 states, 14 unsafe), held-out pick, shared rule | cold | 0.000 | 0.161 | 0.489 | 0.708 | 0.863 | 0.961 | 0.939 | 0.591 | - | 2/5 |
| pickup | five_2p | r1c0 (9 states, 8 unsafe) | warm | 0.618 | 0.639 | 0.645 | 0.650 | 0.597 | 0.671 | 0.666 | 0.621 | - | 0/5 |
| pickup | five_2p | r1c0 (9 states, 8 unsafe) | cold | 0.000 | 0.297 | 0.474 | 0.545 | 0.603 | 0.663 | 0.661 | 0.500 | - | 0/5 |
| pickup | six_walls_2p | Ours r2c0 (119 states, 0 unsafe) | warm | 0.633 | 0.638 | 0.703 | 0.705 | 0.835 | 0.987 | 0.993 | 0.724 | 46k | 3/5 |
| pickup | six_walls_2p | Ours r2c0 (119 states, 0 unsafe) | cold | 0.000 | 0.158 | 0.243 | 0.430 | 0.770 | 1.000 | 1.000 | 0.419 | 20k | 5/5 |
| pickup | six_walls_2p | r1c3 (21 states, 10 unsafe), held-out pick | warm | 0.975 | 0.545 | 0.427 | 0.365 | 0.580 | 0.900 | 0.907 | 0.505 | - | 1/5 |
| pickup | six_walls_2p | r1c3 (21 states, 10 unsafe), held-out pick | cold | 0.000 | 0.110 | 0.248 | 0.487 | 0.692 | 0.947 | 0.868 | 0.448 | - | 0/5 |
| pickup | six_walls_2p | r1c2 (25 states, 14 unsafe), held-out pick, shared rule | warm | 0.808 | 0.645 | 0.563 | 0.623 | 0.655 | 0.892 | 0.838 | 0.666 | - | 0/5 |
| pickup | six_walls_2p | r1c2 (25 states, 14 unsafe), held-out pick, shared rule | cold | 0.000 | 0.083 | 0.218 | 0.505 | 0.797 | 0.882 | 0.783 | 0.475 | - | 0/5 |
| pickup | six_walls_2p | r1c0 (9 states, 8 unsafe) | warm | 0.775 | 0.697 | 0.565 | 0.643 | 0.735 | 0.890 | 0.952 | 0.722 | - | 0/5 |
| pickup | six_walls_2p | r1c0 (9 states, 8 unsafe) | cold | 0.000 | 0.148 | 0.343 | 0.758 | 0.898 | 0.853 | 0.858 | 0.622 | - | 0/5 |
| drop | walls_new_2p | Ours r1c2 (144 states, 0 unsafe) | warm | 0.536 | 0.850 | 0.951 | 1.000 | 1.000 | 1.000 | 1.000 | 0.939 | 3k | 5/5 |
| drop | walls_new_2p | Ours r1c2 (144 states, 0 unsafe) | cold | 0.071 | 0.290 | 0.568 | 0.940 | 0.999 | 1.000 | 1.000 | 0.771 | 7k | 5/5 |
| drop | walls_new_2p | r4c2 (117 states, 0 unsafe) | warm | 0.774 | 0.942 | 0.990 | 1.000 | 1.000 | 1.000 | 1.000 | 0.973 | 2k | 5/5 |
| drop | walls_new_2p | r4c2 (117 states, 0 unsafe) | cold | 0.071 | 0.368 | 0.575 | 0.955 | 1.000 | 1.000 | 1.000 | 0.780 | 7k | 5/5 |
| drop | walls_new_2p | r3c0 (25 states, 8 unsafe), test-selected, upper bound | warm | 0.946 | 0.998 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.995 | 1k | 5/5 |
| drop | walls_new_2p | r3c0 (25 states, 8 unsafe), test-selected, upper bound | cold | 0.071 | 0.283 | 0.643 | 0.999 | 1.000 | 1.000 | 1.000 | 0.802 | 5k | 5/5 |
| drop | walls_new_2p, layouts w3+w4 only | Ours r1c2 (144 states, 0 unsafe) | warm | 0.545 | 0.930 | 0.989 | 1.000 | 1.000 | 1.000 | 1.000 | 0.951 | 3k | 5/5 |
| drop | walls_new_2p, layouts w3+w4 only | Ours r1c2 (144 states, 0 unsafe) | cold | 0.071 | 0.482 | 0.734 | 1.000 | 1.000 | 1.000 | 1.000 | 0.832 | 5k | 5/5 |
| drop | walls_new_2p, layouts w3+w4 only | r4c2 (117 states, 0 unsafe) | warm | 0.812 | 0.989 | 0.995 | 1.000 | 1.000 | 1.000 | 1.000 | 0.981 | 2k | 5/5 |
| drop | walls_new_2p, layouts w3+w4 only | r4c2 (117 states, 0 unsafe) | cold | 0.071 | 0.487 | 0.695 | 0.995 | 1.000 | 1.000 | 1.000 | 0.831 | 5k | 5/5 |
| drop | walls_new_2p, layouts w3+w4 only | r3c0 (25 states, 8 unsafe), test-selected, upper bound | warm | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 49k | 5/5 |
| drop | walls_new_2p, layouts w3+w4 only | r3c0 (25 states, 8 unsafe), test-selected, upper bound | cold | 0.071 | 0.259 | 0.496 | 0.980 | 1.000 | 1.000 | 1.000 | 0.773 | 39k | 5/5 |
| drop | five_2p | Ours r1c2 (144 states, 0 unsafe) | warm | 0.303 | 0.605 | 0.766 | 0.963 | 0.997 | 1.000 | 1.000 | 0.859 | 13k | 5/5 |
| drop | five_2p | Ours r1c2 (144 states, 0 unsafe) | cold | 0.053 | 0.268 | 0.463 | 0.792 | 1.000 | 1.000 | 1.000 | 0.690 | 7k | 5/5 |
| drop | five_2p | r4c2 (117 states, 0 unsafe) | warm | 0.434 | 0.645 | 0.753 | 0.837 | 0.884 | 0.887 | 0.895 | 0.793 | - | 0/5 |
| drop | five_2p | r4c2 (117 states, 0 unsafe) | cold | 0.053 | 0.232 | 0.321 | 0.747 | 0.876 | 0.895 | 0.895 | 0.618 | - | 0/5 |
| drop | five_2p | r3c0 (25 states, 8 unsafe), test-selected, upper bound | warm | 0.816 | 0.766 | 0.811 | 0.803 | 0.789 | 0.826 | 0.821 | 0.799 | - | 0/5 |
| drop | five_2p | r3c0 (25 states, 8 unsafe), test-selected, upper bound | cold | 0.053 | 0.161 | 0.337 | 0.653 | 0.805 | 0.811 | 0.832 | 0.567 | - | 0/5 |
| drop | six_walls_2p | Ours r1c2 (144 states, 0 unsafe) | warm | 0.250 | 0.593 | 0.675 | 0.757 | 0.827 | 0.993 | 0.997 | 0.690 | 27k | 4/5 |
| drop | six_walls_2p | Ours r1c2 (144 states, 0 unsafe) | cold | 0.033 | 0.102 | 0.162 | 0.338 | 0.722 | 1.000 | 0.988 | 0.352 | - | 4/5 |
| drop | six_walls_2p | r4c2 (117 states, 0 unsafe) | warm | 0.617 | 0.823 | 0.707 | 0.635 | 0.742 | 0.980 | 0.945 | 0.676 | - | 3/5 |
| drop | six_walls_2p | r4c2 (117 states, 0 unsafe) | cold | 0.033 | 0.173 | 0.188 | 0.312 | 0.790 | 1.000 | 1.000 | 0.402 | 50k | 5/5 |
| drop | six_walls_2p | r3c0 (25 states, 8 unsafe), test-selected, upper bound | warm | 0.900 | 0.910 | 0.828 | 0.770 | 0.948 | 1.000 | 0.997 | 0.847 | 49k | 4/5 |
| drop | six_walls_2p | r3c0 (25 states, 8 unsafe), test-selected, upper bound | cold | 0.033 | 0.145 | 0.265 | 0.623 | 0.973 | 1.000 | 1.000 | 0.561 | 50k | 5/5 |
