# With and without feedback, five of seven domains

**Taxi and the new Office are missing** (Taxi's 60 maps are being scored; Office's new LLM runs go on). The planned test is over all seven
domains, so this table is not the final answer. Analysis as fixed in PLAN.md and FINAL_TEST.md: feedback helps if feedback minus none is at
least +.05 and its 95% interval is above 0. **In these five domains the gain is +.039 [-.000, +.086]: the bar is not met.**

## Main measure: whole task within 300 steps

| Domain | Round 1 | 12, no feedback | 12, feedback |
|---|---|---|---|
| goldminer | 0.762 | 0.920 | 0.962 |
| craftworld | 0.959 | 0.976 | 0.978 |
| minigrid | 0.915 | 0.918 | 0.918 |
| dungeon | 0.674 | 0.829 | 0.844 |
| boxworld | 0.528 | 0.806 | 0.941 |

Main measure, whole task on fresh maps (intervals from resampling runs and maps):
  feedback minus none: +0.039 [-0.000, +0.086]
  none minus first: +0.122 [+0.041, +0.215]
  feedback minus first: +0.161 [+0.081, +0.252]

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
| boxworld pick_key | 4 / 0 | 0 / 0 | 0.142 / 0.092 | 0.877 / 0.980 |
| boxworld unlock | 0 / 0 | 0 / 0 | 0.148 / 0.127 | 0.729 / 0.791 |
(no feedback / feedback)
  validation success, feedback minus none: +0.025 [-0.009, +0.059]
  unsafe share, feedback minus none: -0.005 [-0.019, +0.008]

## Second measure: within twice the planner's steps (Box World has one measure)

| Domain | Round 1 | 12, no feedback | 12, feedback |
|---|---|---|---|
| goldminer | 0.759 | 0.915 | 0.890 |
| craftworld | 0.888 | 0.901 | 0.902 |
| minigrid | 0.915 | 0.917 | 0.918 |
| dungeon | 0.674 | 0.829 | 0.844 |
| boxworld | 0.528 | 0.806 | 0.941 |

Main measure, whole task on fresh maps (intervals from resampling runs and maps):
  feedback minus none: +0.025 [-0.011, +0.072]
  none minus first: +0.121 [+0.039, +0.213]
  feedback minus first: +0.146 [+0.062, +0.241]

## Operators, rounds 1, 2, 3 (mean over the candidates)

```
feedback train      reached    0.903   0.893   0.919
feedback train      loop       0.078   0.107   0.078
feedback train      reward     9.294   8.973   9.334
feedback train      no loops   0.500   0.500   0.537
feedback validation reached    0.809   0.838   0.868
feedback validation loop       0.159   0.149   0.120
feedback validation reward     7.374   7.638   8.082
feedback validation no loops   0.183   0.196   0.200
none     train      reached    0.903   0.921   0.878
none     train      loop       0.078   0.073   0.100
none     train      reward     9.294   9.338   8.960
none     train      no loops   0.500   0.500   0.479
none     validation reached    0.809   0.829   0.815
none     validation loop       0.159   0.154   0.144
none     validation reward     7.374   7.412   7.437
none     validation no loops   0.183   0.183   0.204
```
