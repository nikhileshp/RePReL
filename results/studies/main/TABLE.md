
## Pick rule: no loop from the plans' starts, then validation

**Distance around** (complete runs of 5 in brackets)

| Domain | first 4 candidates | no feedback | LESR-style feedback | ours | the LLM writes the policy |
|---|---|---|---|---|---|
| goldminer | 0.171 (2) | 0.431 (5) | 0.554 (4) | 0.464 (5) | 0.738 (4) |
| craftworld | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) |
| minigrid | 0.798 (4) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 0.600 (3) |
| dungeon | 0.710 (4) | 0.622 (4) | 0.960 (5) | 0.902 (5) | 0.971 (5) |
| office | 0.800 (4) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) |
| taxi | 0.980 (5) | 1.000 (5) | 1.000 (5) | 0.980 (5) | 1.000 (5) |
| boxworld | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) |
| mean | 0.780 | 0.865 | 0.931 | 0.907 | 0.901 |

- ours minus first 4 candidates: +0.127 [+0.044, +0.222]
- ours minus no feedback: +0.042 [-0.017, +0.105]
- ours minus LESR-style feedback: -0.024 [-0.052, +0.002]
- ours minus the LLM writes the policy: +0.005 [-0.065, +0.081]

**Distance through** (complete runs of 5 in brackets)

| Domain | first 4 candidates | no feedback | LESR-style feedback | ours | the LLM writes the policy |
|---|---|---|---|---|---|
| goldminer | 0.000 (0) | 0.126 (1) | 0.101 (1) | 0.000 (0) | 0.000 (0) |
| craftworld | 0.176 (1) | 0.553 (3) | 0.176 (1) | 0.747 (4) | 0.985 (5) |
| minigrid | 0.000 (0) | 0.000 (0) | 0.000 (0) | 0.000 (0) | 0.000 (0) |
| dungeon | 0.000 (0) | 0.099 (2) | 0.114 (2) | 0.000 (1) | 0.778 (4) |
| office | 0.200 (1) | 0.600 (3) | 0.600 (3) | 0.600 (3) | 0.999 (5) |
| taxi | 0.980 (5) | 1.000 (5) | 1.000 (5) | 0.980 (5) | 1.000 (5) |
| boxworld | 0.000 (0) | 0.000 (0) | 0.000 (0) | 0.000 (0) | 0.000 (0) |
| mean | 0.194 | 0.340 | 0.284 | 0.332 | 0.537 |

- ours minus first 4 candidates: +0.139 [+0.056, +0.224]
- ours minus no feedback: -0.007 [-0.155, +0.141]
- ours minus LESR-style feedback: +0.048 [-0.062, +0.151]
- ours minus the LLM writes the policy: -0.205 [-0.295, -0.115]

## Pick rule: validation only (before December 31)

**Distance around** (complete runs of 5 in brackets)

| Domain | first 4 candidates | no feedback | LESR-style feedback | ours | the LLM writes the policy |
|---|---|---|---|---|---|
| goldminer | 0.298 (5) | 0.448 (5) | 0.609 (5) | 0.619 (5) | 0.738 (5) |
| craftworld | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) |
| minigrid | 0.992 (5) | 0.998 (5) | 0.998 (5) | 0.992 (5) | 0.951 (5) |
| dungeon | 0.902 (5) | 0.773 (5) | 0.918 (5) | 0.902 (5) | 0.971 (5) |
| office | 0.997 (5) | 0.997 (5) | 0.997 (5) | 0.997 (5) | 1.000 (5) |
| taxi | 0.977 (5) | 0.953 (5) | 0.978 (5) | 0.954 (5) | 1.000 (5) |
| boxworld | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) | 1.000 (5) |
| mean | 0.881 | 0.881 | 0.929 | 0.924 | 0.951 |

- ours minus first 4 candidates: +0.043 [+0.007, +0.079]
- ours minus no feedback: +0.042 [-0.001, +0.089]
- ours minus LESR-style feedback: -0.005 [-0.022, +0.015]
- ours minus the LLM writes the policy: -0.028 [-0.059, +0.002]

**Distance through** (complete runs of 5 in brackets)

| Domain | first 4 candidates | no feedback | LESR-style feedback | ours | the LLM writes the policy |
|---|---|---|---|---|---|
| goldminer | 0.762 (5) | 0.920 (5) | 0.953 (5) | 0.962 (5) | 1.000 (5) |
| craftworld | 0.959 (5) | 0.976 (5) | 0.979 (5) | 0.978 (5) | 0.985 (5) |
| minigrid | 0.915 (5) | 0.918 (5) | 0.907 (5) | 0.918 (5) | 0.935 (5) |
| dungeon | 0.674 (4) | 0.829 (5) | 0.829 (5) | 0.844 (5) | 0.947 (5) |
| office | 0.819 (5) | 0.974 (5) | 0.977 (5) | 0.974 (5) | 0.999 (5) |
| taxi | 0.977 (5) | 0.953 (5) | 0.978 (5) | 0.954 (5) | 1.000 (5) |
| boxworld | 0.528 (5) | 0.806 (5) | 0.956 (5) | 0.941 (5) | 0.896 (5) |
| mean | 0.805 | 0.911 | 0.940 | 0.939 | 0.966 |

- ours minus first 4 candidates: +0.134 [+0.068, +0.208]
- ours minus no feedback: +0.028 [-0.003, +0.064]
- ours minus LESR-style feedback: -0.001 [-0.021, +0.017]
- ours minus the LLM writes the policy: -0.027 [-0.052, +0.001]
