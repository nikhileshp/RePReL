# With and without feedback, all seven domains

Bar, fixed in PLAN.md before the calls: feedback helps if feedback minus none is at least +.05 and its 95% interval is above 0. **Result: +.028
[-.003, +.064]. The bar is not met; no gain from feedback was shown** (which does not mean that there is none). 12 candidates instead of 4,
without feedback: +.106 [+.041, +.180]. Office: new rules (blocking plants). Taxi: 60 maps, five kinds, 12 each. Earlier tables with fewer
domains: TABLE_without_office.md, TABLE_without_taxi_office.md.

## Main measure: whole task within the step limit (300; Office 600)

| Domain | Round 1 | 12, no feedback | 12, feedback |
|---|---|---|---|
| goldminer | 0.762 | 0.920 | 0.962 |
| craftworld | 0.959 | 0.976 | 0.978 |
| minigrid | 0.915 | 0.918 | 0.918 |
| dungeon | 0.674 | 0.829 | 0.844 |
| office | 0.819 | 0.974 | 0.974 |
| taxi | 0.977 | 0.953 | 0.954 |
| boxworld | 0.528 | 0.806 | 0.941 |

Main measure, whole task on fresh maps (intervals from resampling runs and maps):
  feedback minus none: +0.028 [-0.003, +0.064]
  none minus first: +0.106 [+0.041, +0.180]
  feedback minus first: +0.134 [+0.068, +0.208]

| Operator | crashed | safe | unsafe share | validation, mean of rounds 2-3 |
|---|---|---|---|---|
| goldminer get | 0 / 0 | 0 / 0 | 0.125 / 0.106 | 0.981 / 0.986 |
| goldminer reach | 0 / 0 | 0 / 0 | 0.353 / 0.333 | 0.826 / 0.864 |
| goldminer mine | 0 / 0 | 0 / 0 | 0.283 / 0.235 | 0.700 / 0.681 |
| craftworld pick | 0 / 0 | 0 / 0 | 0.110 / 0.173 | 0.950 / 0.864 |
| craftworld go_to | 0 / 0 | 0 / 0 | 0.070 / 0.126 | 0.958 / 0.973 |
| minigrid pickup | 0 / 0 | 0 / 0 | 0.511 / 0.468 | 0.915 / 0.877 |
| minigrid unlock | 0 / 0 | 0 / 0 | 0.509 / 0.476 | 0.942 / 0.955 |
| minigrid reach | 0 / 0 | 0 / 0 | 0.421 / 0.477 | 0.501 / 0.714 |
| dungeon attack_enemy | 0 / 0 | 0 / 0 | 0.272 / 0.302 | 0.869 / 0.784 |
| dungeon get_key_in_door | 0 / 0 | 0 / 0 | 0.259 / 0.229 | 0.830 / 0.903 |
| office pickup | 0 / 0 | 0 / 0 | 0.187 / 0.226 | 0.973 / 0.934 |
| office deliver | 0 / 0 | 0 / 0 | 0.227 / 0.200 | 0.907 / 0.989 |
| taxi pickup | 0 / 0 | 39 / 31 | 0.015 / 0.090 | 1.000 / 0.974 |
| taxi drop | 0 / 0 | 38 / 30 | 0.003 / 0.030 | 0.950 / 0.754 |
| boxworld pick_key | 4 / 0 | 0 / 0 | 0.142 / 0.092 | 0.877 / 0.980 |
| boxworld unlock | 0 / 0 | 0 / 0 | 0.148 / 0.127 | 0.729 / 0.791 |
(no feedback / feedback)
  validation success, feedback minus none: +0.007 [-0.022, +0.037]
  unsafe share, feedback minus none: +0.003 [-0.009, +0.017]

## Second measure: within twice the planner's steps (Taxi and Box World have one measure)

| Domain | Round 1 | 12, no feedback | 12, feedback |
|---|---|---|---|
| goldminer | 0.759 | 0.915 | 0.890 |
| craftworld | 0.888 | 0.901 | 0.902 |
| minigrid | 0.915 | 0.917 | 0.918 |
| dungeon | 0.674 | 0.829 | 0.844 |
| office | 0.818 | 0.972 | 0.972 |
| taxi | 0.977 | 0.953 | 0.954 |
| boxworld | 0.528 | 0.806 | 0.941 |

Main measure, whole task on fresh maps (intervals from resampling runs and maps):
  feedback minus none: +0.018 [-0.011, +0.053]
  none minus first: +0.105 [+0.040, +0.178]
  feedback minus first: +0.123 [+0.056, +0.199]
