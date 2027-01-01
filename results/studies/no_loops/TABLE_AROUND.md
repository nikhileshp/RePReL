
## Pick rule: no loop from the plans' starts, then validation

**Distance around** (complete runs of 5 in brackets)

| Domain | first 4 candidates | no feedback | LESR-style feedback | ours | the LLM writes the policy | no loops as feedback |
|---|---|---|---|---|---|---|
| goldminer | 0.171 (2) | 0.431 (5) | 0.554 (4) | 0.464 (5) | 0.738 (4) | 0.806 (5) |
| craftworld | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) |
| minigrid | 0.798 (4) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 0.600 (3) | 1.000 (5) |
| dungeon | 0.710 (4) | 0.622 (4) | 0.960 (5) | 0.902 (5) | 0.971 (5) | 0.943 (5) |
| office | 0.800 (4) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) |
| taxi | 0.980 (5) | 1.000 (5) | 1.000 (5) | 0.980 (5) | 1.000 (5) | 1.000 (5) |
| boxworld | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) |
| mean | 0.780 | 0.865 | 0.931 | 0.907 | 0.901 | 0.964 |

- ours minus first 4 candidates: +0.127 [+0.044, +0.222]
- ours minus no feedback: +0.042 [-0.017, +0.105]
- ours minus LESR-style feedback: -0.024 [-0.052, +0.002]
- ours minus the LLM writes the policy: +0.005 [-0.065, +0.081]
- ours minus no loops as feedback: -0.058 [-0.095, -0.023]

**Distance through** (complete runs of 5 in brackets)

| Domain | first 4 candidates | no feedback | LESR-style feedback | ours | the LLM writes the policy | no loops as feedback |
|---|---|---|---|---|---|---|
| goldminer | 0.000 (0) | 0.126 (1) | 0.101 (1) | 0.000 (0) | 0.000 (0) | 0.000 (0) |
| craftworld | 0.176 (1) | 0.553 (3) | 0.176 (1) | 0.747 (4) | 0.985 (5) | 0.570 (3) |
| minigrid | 0.000 (0) | 0.000 (0) | 0.000 (0) | 0.000 (0) | 0.000 (0) | 0.000 (0) |
| dungeon | 0.000 (0) | 0.099 (2) | 0.114 (2) | 0.000 (1) | 0.778 (4) | 0.000 (0) |
| office | 0.200 (1) | 0.600 (3) | 0.600 (3) | 0.600 (3) | 0.999 (5) | 0.400 (2) |
| taxi | 0.980 (5) | 1.000 (5) | 1.000 (5) | 0.980 (5) | 1.000 (5) | 1.000 (5) |
| boxworld | 0.000 (0) | 0.000 (0) | 0.000 (0) | 0.000 (0) | 0.000 (0) | 0.000 (0) |
| mean | 0.194 | 0.340 | 0.284 | 0.332 | 0.537 | 0.281 |

- ours minus first 4 candidates: +0.139 [+0.056, +0.224]
- ours minus no feedback: -0.007 [-0.155, +0.141]
- ours minus LESR-style feedback: +0.048 [-0.062, +0.151]
- ours minus the LLM writes the policy: -0.205 [-0.295, -0.115]
- ours minus no loops as feedback: +0.051 [-0.088, +0.168]

## Pick rule: validation only (before December 31)

**Distance around** (complete runs of 5 in brackets)

| Domain | first 4 candidates | no feedback | LESR-style feedback | ours | the LLM writes the policy | no loops as feedback |
|---|---|---|---|---|---|---|
| goldminer | 0.298 (5) | 0.448 (5) | 0.609 (5) | 0.619 (5) | 0.738 (5) | 0.877 (5) |
| craftworld | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) |
| minigrid | 0.992 (5) | 0.998 (5) | 0.998 (5) | 0.992 (5) | 0.951 (5) | 1.000 (5) |
| dungeon | 0.902 (5) | 0.773 (5) | 0.918 (5) | 0.902 (5) | 0.971 (5) | 0.943 (5) |
| office | 0.997 (5) | 0.997 (5) | 0.997 (5) | 0.997 (5) | 1.000 (5) | 0.997 (5) |
| taxi | 0.977 (5) | 0.953 (5) | 0.978 (5) | 0.954 (5) | 1.000 (5) | 1.000 (5) |
| boxworld | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) |
| mean | 0.881 | 0.881 | 0.929 | 0.924 | 0.951 | 0.974 |

- ours minus first 4 candidates: +0.043 [+0.007, +0.079]
- ours minus no feedback: +0.042 [-0.001, +0.089]
- ours minus LESR-style feedback: -0.005 [-0.022, +0.015]
- ours minus the LLM writes the policy: -0.028 [-0.059, +0.002]
- ours minus no loops as feedback: -0.050 [-0.093, -0.016]

**Distance through** (complete runs of 5 in brackets)

| Domain | first 4 candidates | no feedback | LESR-style feedback | ours | the LLM writes the policy | no loops as feedback |
|---|---|---|---|---|---|---|
| goldminer | 0.762 (5) | 0.920 (5) | 0.953 (5) | 0.962 (5) | 1.000 (5) | 1.000 (5) |
| craftworld | 0.959 (5) | 0.976 (5) | 0.979 (5) | 0.978 (5) | 0.985 (5) | 0.985 (5) |
| minigrid | 0.915 (5) | 0.918 (5) | 0.907 (5) | 0.918 (5) | 0.935 (5) | 0.919 (5) |
| dungeon | 0.674 (4) | 0.829 (5) | 0.829 (5) | 0.844 (5) | 0.947 (5) | 0.734 (5) |
| office | 0.819 (5) | 0.974 (5) | 0.977 (5) | 0.974 (5) | 0.999 (5) | 0.962 (5) |
| taxi | 0.977 (5) | 0.953 (5) | 0.978 (5) | 0.954 (5) | 1.000 (5) | 1.000 (5) |
| boxworld | 0.528 (5) | 0.806 (5) | 0.956 (5) | 0.941 (5) | 0.896 (5) | 0.931 (5) |
| mean | 0.805 | 0.911 | 0.940 | 0.939 | 0.966 | 0.933 |

- ours minus first 4 candidates: +0.134 [+0.068, +0.208]
- ours minus no feedback: +0.028 [-0.003, +0.064]
- ours minus LESR-style feedback: -0.001 [-0.021, +0.017]
- ours minus the LLM writes the policy: -0.027 [-0.052, +0.001]
- ours minus no loops as feedback: +0.006 [-0.022, +0.042]

## Usable candidates of rounds 2 and 3, distance around

| Operator | no feedback | ours | LESR-style feedback | no loops as feedback |
|---|---|---|---|---|
| goldminer get | 0.90 | 0.97 | 0.90 | 0.97 |
| goldminer reach | 0.05 | 0.17 | 0.30 | 0.33 |
| goldminer mine | 0.72 | 1.00 | 0.90 | 0.85 |
| craftworld pick | 0.95 | 0.85 | 0.88 | 0.93 |
| craftworld go_to | 1.00 | 1.00 | 0.97 | 1.00 |
| minigrid pickup | 0.82 | 1.00 | 0.88 | 0.97 |
| minigrid unlock | 0.90 | 0.93 | 0.85 | 0.95 |
| minigrid reach | 0.65 | 0.90 | 0.60 | 0.57 |
| dungeon attack_enemy | 0.33 | 0.50 | 0.65 | 0.65 |
| dungeon get_key_in_door | 0.30 | 0.57 | 0.42 | 0.45 |
| office pickup | 0.93 | 0.90 | 1.00 | 0.95 |
| office deliver | 0.78 | 0.93 | 0.93 | 0.95 |
| taxi pickup | 1.00 | 0.97 | 0.85 | 0.95 |
| taxi drop | 0.95 | 0.75 | 0.90 | 0.88 |
| boxworld pick_key | 0.93 | 1.00 | 1.00 | 0.97 |
| boxworld unlock | 1.00 | 0.95 | 0.93 | 1.00 |
| mean | 0.762 | 0.838 | 0.809 | 0.836 |

- ours minus no feedback: +0.075 [+0.027, +0.123]
- no loops as feedback minus no feedback: +0.073 [+0.017, +0.128]
- no loops as feedback minus ours: -0.002 [-0.042, +0.039]
