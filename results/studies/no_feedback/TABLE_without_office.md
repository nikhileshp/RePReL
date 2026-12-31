# With and without feedback, six of seven domains

**The new Office is missing**; its scoring runs. The planned test is over all seven domains. Bar (PLAN.md): feedback minus none at least
+.05 with a 95% interval above 0. **In these six domains: +.033 [-.001, +.074], the bar is not met.** Taxi: 60 maps, 12 per size, of which
only the 10x10 maps with 8 places are not at 1.000 (round 1 .883, no feedback .765, feedback .772).

| Domain | Round 1 | 12, no feedback | 12, feedback |
|---|---|---|---|
| goldminer | 0.762 | 0.920 | 0.962 |
| craftworld | 0.959 | 0.976 | 0.978 |
| minigrid | 0.915 | 0.918 | 0.918 |
| dungeon | 0.674 | 0.829 | 0.844 |
| taxi | 0.977 | 0.953 | 0.954 |
| boxworld | 0.528 | 0.806 | 0.941 |

Main measure, whole task on fresh maps (intervals from resampling runs and maps):
  feedback minus none: +0.033 [-0.001, +0.074]
  none minus first: +0.098 [+0.031, +0.174]
  feedback minus first: +0.131 [+0.065, +0.203]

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
| taxi pickup | 0 / 0 | 39 / 31 | 0.015 / 0.090 | 1.000 / 0.974 |
| taxi drop | 0 / 0 | 38 / 30 | 0.003 / 0.030 | 0.950 / 0.754 |
| boxworld pick_key | 4 / 0 | 0 / 0 | 0.142 / 0.092 | 0.877 / 0.980 |
| boxworld unlock | 0 / 0 | 0 / 0 | 0.148 / 0.127 | 0.729 / 0.791 |
(no feedback / feedback)
  validation success, feedback minus none: +0.005 [-0.028, +0.039]
  unsafe share, feedback minus none: +0.003 [-0.012, +0.018]
