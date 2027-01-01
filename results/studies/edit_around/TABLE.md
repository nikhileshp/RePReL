
## Pick rule: no loop from the plans' starts, then validation

| Domain | ours | edit | ours per run | edit per run |
|---|---|---|---|---|
| goldminer | 0.488 | 0.345 | [0.68, 0.24, 0.68, 0.17, 0.68] | [0.03, 0.24, 0.61, 0.17, 0.68] |
| minigrid | 1.000 | 1.000 | [1.0, 1.0, 1.0, 1.0, 1.0] | [1.0, 1.0, 1.0, 1.0, 1.0] |
| dungeon | 0.809 | 0.609 | [0.68, 0.68, 0.68, 1.0, 1.0] | [0.0, 0.68, 0.68, 0.68, 1.0] |

edit minus ours, whole task: -0.114 [-0.231, -0.014]; condition not met

## Pick rule: validation only

| Domain | ours | edit | ours per run | edit per run |
|---|---|---|---|---|
| goldminer | 0.574 | 0.427 | [0.68, 0.68, 0.68, 0.17, 0.68] | [0.03, 0.66, 0.61, 0.17, 0.68] |
| minigrid | 0.991 | 0.978 | [1.0, 1.0, 1.0, 0.96, 1.0] | [1.0, 1.0, 1.0, 0.94, 0.96] |
| dungeon | 0.809 | 0.737 | [0.68, 0.68, 0.68, 1.0, 1.0] | [0.64, 0.68, 0.68, 0.68, 1.0] |

edit minus ours, whole task: -0.077 [-0.172, -0.010]; condition not met

| Operator | side | no loop from the plans' starts, rounds 2 and 3 | mean validation, rounds 2 and 3 | usable (validation at least .98) | pick's validation | pick's abstract states | pick's round |
|---|---|---|---|---|---|---|---|
| goldminer reach | ours | 33 of 40 | 0.385 | 7 of 40 | [1.0, 1.0, 1.0, 0.5, 1.0] | [2, 2, 2, 4, 2] | [3, 1, 3, 1, 1] |
| goldminer reach | edit | 30 of 40 | 0.408 | 5 of 40 | [0.5, 1.0, 0.95, 0.5, 1.0] | [2, 2, 4, 4, 2] | [1, 1, 2, 1, 1] |
| goldminer mine | ours | 14 of 40 | 1.000 | 40 of 40 | [1.0, 1.0, 1.0, 1.0, 1.0] | [12, 26, 12, 15, 12] | [2, 1, 2, 2, 2] |
| goldminer mine | edit | 19 of 40 | 1.000 | 40 of 40 | [1.0, 1.0, 1.0, 1.0, 1.0] | [17, 26, 21, 15, 15] | [2, 1, 2, 2, 1] |
| minigrid reach | ours | 40 of 40 | 0.924 | 36 of 40 | [1.0, 1.0, 1.0, 1.0, 1.0] | [4, 4, 8, 2, 3] | [3, 2, 1, 2, 3] |
| minigrid reach | edit | 32 of 40 | 0.635 | 7 of 40 | [1.0, 1.0, 1.0, 0.83, 0.61] | [28, 5, 8, 27, 97] | [1, 1, 1, 1, 3] |
| dungeon get_key_in_door | ours | 23 of 40 | 0.879 | 23 of 40 | [1.0, 1.0, 1.0, 1.0, 1.0] | [30, 12, 9, 6, 6] | [2, 1, 2, 3, 3] |
| dungeon get_key_in_door | edit | 26 of 40 | 0.829 | 24 of 40 | [1.0, 1.0, 1.0, 1.0] | [12, 12, 9, 9] | [1, 1, 2, 1] |

features changed per candidate: {1: 160} ; 40 calls
