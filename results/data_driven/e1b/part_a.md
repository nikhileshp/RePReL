## Part a. N2, the corrected negative control

Git hash `3c25bb3`; `uv run python scripts/data_driven_e1b.py --part a`; wall time 95.7 s. Domain type: deterministic.


Rule that produced the verdicts: the conflict rule (deterministic domain). The next value of a kept summary variable is not certified.

| source | checks | cells with two outcomes | blames on own targets | the blames, per target (rule) | support, min-max | blames with `dest(P,Location)` | unexplained profiles on own targets | rule used per own target (target checks) |
|---|---|---|---|---|---|---|---|---|
| a | 400 | 0 | 0 | none | n/a | 0 | 0 | exact conflict rule: 2000 |
| b | 160 | 0 | 0 | none | n/a | 0 | 0 | exact conflict rule: 800 |

### Score, failure on, in-scope rows (lower is better)

Errors on own targets of held-out trajectories (20%); size = kept variables not about P.

| source and setting | candidate | errors, all own targets | size | full score | errors on reward and done | score on reward and done only | errors on summary targets (not in the score) |
|---|---|---|---|---|---|---|---|
| a, 2 passengers, cap 50, n = 100,000 | H | 151.0 [140.4, 160.2] (118.0-171.0) | 1 | 152.0 [141.6, 161.2] (119.0-172.0) | 100.6 [93.6, 106.8] (78.0-114.0) | 101.6 [94.6, 107.8] (79.0-115.0) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 2 passengers, cap 50, n = 100,000 | N | 50.4 [47.2, 53.4] (40.0-57.0) | 2 | 52.4 [49.1, 55.4] (42.0-59.0) | 0.0 [0.0, 0.0] (0.0-0.0) | 2.0 [2.0, 2.0] (2.0-2.0) | 149.9 [143.1, 156.8] (132.0-169.0) |
| a, 2 passengers, cap 50, n = 100,000 | N2 | 0.0 [0.0, 0.0] (0.0-0.0) | 2 | 2.0 [2.0, 2.0] (2.0-2.0) | 0.0 [0.0, 0.0] (0.0-0.0) | 2.0 [2.0, 2.0] (2.0-2.0) | 149.9 [143.0, 156.8] (132.0-169.0) |
| a, 2 passengers, cap 50, n = 100,000 | positive | 251.8 [234.7, 266.5] (198.0-285.0) | 1 | 252.8 [236.2, 268.0] (199.0-286.0) | 201.4 [187.8, 213.6] (158.0-228.0) | 202.4 [188.8, 214.2] (159.0-229.0) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 2 passengers, cap 1000, n = 100,000 | H | 53.7 [51.0, 56.8] (48.0-62.0) | 1 | 54.7 [52.0, 57.7] (49.0-63.0) | 34.2 [32.6, 36.0] (30.0-38.0) | 35.2 [33.6, 37.0] (31.0-39.0) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 2 passengers, cap 1000, n = 100,000 | N | 19.5 [18.3, 20.9] (17.0-24.0) | 2 | 21.5 [20.3, 22.9] (19.0-26.0) | 0.0 [0.0, 0.0] (0.0-0.0) | 2.0 [2.0, 2.0] (2.0-2.0) | 49.0 [42.9, 56.0] (37.0-71.0) |
| a, 2 passengers, cap 1000, n = 100,000 | N2 | 0.0 [0.0, 0.0] (0.0-0.0) | 2 | 2.0 [2.0, 2.0] (2.0-2.0) | 0.0 [0.0, 0.0] (0.0-0.0) | 2.0 [2.0, 2.0] (2.0-2.0) | 49.0 [42.9, 55.8] (37.0-71.0) |
| a, 2 passengers, cap 1000, n = 100,000 | positive | 92.7 [87.7, 98.3] (83.0-110.0) | 1 | 93.7 [88.6, 99.4] (84.0-111.0) | 73.2 [69.2, 77.6] (66.0-86.0) | 74.2 [70.4, 78.6] (67.0-87.0) | 0.0 [0.0, 0.0] (0.0-0.0) |
| b, 2 passengers, whole run | H | 1845.7 [1759.2, 1934.1] (1642.0-2060.0) | 1 | 1846.7 [1761.2, 1936.5] (1643.0-2061.0) | 11.8 [8.8, 15.2] (4.0-22.0) | 12.8 [9.8, 16.2] (5.0-23.0) | 0.0 [0.0, 0.0] (0.0-0.0) |
| b, 2 passengers, whole run | N | 1833.9 [1746.9, 1921.8] (1634.0-2048.0) | 2 | 1835.9 [1748.7, 1925.6] (1636.0-2050.0) | 0.0 [0.0, 0.0] (0.0-0.0) | 2.0 [2.0, 2.0] (2.0-2.0) | 39.0 [31.1, 47.2] (19.0-63.0) |
| b, 2 passengers, whole run | N2 | 0.0 [0.0, 0.0] (0.0-0.0) | 2 | 2.0 [2.0, 2.0] (2.0-2.0) | 0.0 [0.0, 0.0] (0.0-0.0) | 2.0 [2.0, 2.0] (2.0-2.0) | 39.0 [31.0, 47.2] (19.0-63.0) |
| b, 2 passengers, whole run | positive | 280.8 [260.7, 302.7] (228.0-354.0) | 1 | 281.8 [261.7, 304.6] (229.0-355.0) | 187.2 [174.0, 202.2] (152.0-236.0) | 188.2 [174.6, 202.6] (153.0-237.0) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 3 passengers, cap 50, n = 100,000 | H | 392.8 [375.4, 410.2] (346.0-434.0) | 1 | 393.8 [375.6, 410.9] (347.0-435.0) | 315.2 [296.2, 333.6] (264.0-354.0) | 316.2 [297.4, 334.6] (265.0-355.0) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 3 passengers, cap 50, n = 100,000 | N | 77.6 [73.8, 80.8] (65.0-82.0) | 2 | 79.6 [75.7, 82.8] (67.0-84.0) | 0.0 [0.0, 0.0] (0.0-0.0) | 2.0 [2.0, 2.0] (2.0-2.0) | 320.7 [291.5, 346.7] (234.0-385.0) |
| a, 3 passengers, cap 50, n = 100,000 | N2 | 0.0 [0.0, 0.0] (0.0-0.0) | 2 | 2.0 [2.0, 2.0] (2.0-2.0) | 0.0 [0.0, 0.0] (0.0-0.0) | 2.0 [2.0, 2.0] (2.0-2.0) | 320.7 [291.6, 346.0] (234.0-385.0) |
| a, 3 passengers, cap 50, n = 100,000 | positive | 547.8 [532.4, 564.4] (514.0-594.0) | 1 | 548.8 [533.6, 565.0] (515.0-595.0) | 470.2 [454.0, 486.4] (432.0-514.0) | 471.2 [454.8, 487.6] (433.0-515.0) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 3 passengers, cap 1000, n = 100,000 | H | 118.7 [104.2, 135.1] (87.0-171.0) | 1 | 119.7 [104.8, 135.6] (88.0-172.0) | 92.6 [77.8, 108.6] (60.0-148.0) | 93.6 [79.0, 110.0] (61.0-149.0) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 3 passengers, cap 1000, n = 100,000 | N | 26.1 [24.2, 28.2] (22.0-31.0) | 2 | 28.1 [26.2, 30.1] (24.0-33.0) | 0.0 [0.0, 0.0] (0.0-0.0) | 2.0 [2.0, 2.0] (2.0-2.0) | 120.5 [94.5, 150.9] (70.0-214.0) |
| a, 3 passengers, cap 1000, n = 100,000 | N2 | 0.0 [0.0, 0.0] (0.0-0.0) | 2 | 2.0 [2.0, 2.0] (2.0-2.0) | 0.0 [0.0, 0.0] (0.0-0.0) | 2.0 [2.0, 2.0] (2.0-2.0) | 120.5 [94.8, 149.8] (70.0-214.0) |
| a, 3 passengers, cap 1000, n = 100,000 | positive | 167.9 [152.5, 184.8] (139.0-221.0) | 1 | 168.9 [153.7, 185.9] (140.0-222.0) | 141.8 [127.4, 158.4] (114.0-198.0) | 142.8 [128.2, 159.6] (115.0-199.0) | 0.0 [0.0, 0.0] (0.0-0.0) |
| b, 3 passengers, whole run | H | 2130.1 [2039.5, 2226.0] (1912.0-2349.0) | 1 | 2131.1 [2039.7, 2225.3] (1913.0-2350.0) | 46.8 [42.0, 51.2] (34.0-56.0) | 47.8 [43.2, 52.2] (35.0-57.0) | 0.0 [0.0, 0.0] (0.0-0.0) |
| b, 3 passengers, whole run | N | 2083.3 [1995.1, 2175.8] (1868.0-2295.0) | 2 | 2085.3 [1994.4, 2178.5] (1870.0-2297.0) | 0.0 [0.0, 0.0] (0.0-0.0) | 2.0 [2.0, 2.0] (2.0-2.0) | 71.4 [60.7, 81.3] (42.0-91.0) |
| b, 3 passengers, whole run | N2 | 0.0 [0.0, 0.0] (0.0-0.0) | 2 | 2.0 [2.0, 2.0] (2.0-2.0) | 0.0 [0.0, 0.0] (0.0-0.0) | 2.0 [2.0, 2.0] (2.0-2.0) | 71.4 [60.7, 81.0] (42.0-91.0) |
| b, 3 passengers, whole run | positive | 342.9 [320.7, 362.1] (264.0-396.0) | 1 | 343.9 [321.1, 363.7] (265.0-397.0) | 228.6 [213.6, 241.6] (176.0-264.0) | 229.6 [214.2, 242.6] (177.0-265.0) | 0.0 [0.0, 0.0] (0.0-0.0) |

### G and p-values of N2 at the largest n (reported apart; they change no verdict)

For every own target and every variable outside its parents: the result of five draws of the independence test on all rows. `n/a` = no group in which both the variable and the outcome take two values.

| target | variable | result of the five p-values | logs and settings |
|---|---|---|---|
| `done` | `delivered(P)` | n/a | 120 |
| `done` | `dest(P,Location)` | n/a | 120 |
| `done` | `others:count` | n/a | 120 |
| `done` | `others:required` | n/a | 120 |
| `next:at(P,Location)` | `delivered(P)` | n/a | 120 |
| `next:at(P,Location)` | `dest(P,Location)` | n/a | 120 |
| `next:at(P,Location)` | `in(P,taxi)` | n/a | 120 |
| `next:at(P,Location)` | `others:count` | n/a | 120 |
| `next:at(P,Location)` | `others:on_agent_cell` | n/a | 120 |
| `next:at(P,Location)` | `others:required` | n/a | 120 |
| `next:at(taxi,Location)` | `at(P,Location)` | n/a | 120 |
| `next:at(taxi,Location)` | `delivered(P)` | n/a | 120 |
| `next:at(taxi,Location)` | `dest(P,Location)` | n/a | 120 |
| `next:at(taxi,Location)` | `in(P,taxi)` | n/a | 120 |
| `next:at(taxi,Location)` | `others:count` | n/a | 120 |
| `next:at(taxi,Location)` | `others:on_agent_cell` | n/a | 120 |
| `next:at(taxi,Location)` | `others:required` | n/a | 120 |
| `next:in(P,taxi)` | `delivered(P)` | n/a | 120 |
| `next:in(P,taxi)` | `dest(P,Location)` | n/a | 120 |
| `next:in(P,taxi)` | `others:count` | n/a | 120 |
| `next:in(P,taxi)` | `others:on_agent_cell` | n/a | 120 |
| `next:in(P,taxi)` | `others:required` | n/a | 120 |
| `reward` | `delivered(P)` | n/a | 120 |
| `reward` | `dest(P,Location)` | n/a | 120 |
| `reward` | `others:count` | n/a | 120 |
| `reward` | `others:required` | n/a | 120 |

- Prediction a HELD: N2 has 0 cells with two outcomes, 0 blames on own targets and 0 blames with dest(P,Location), in 560 checks.
- Prediction a-score (a, 2 passengers, cap 50, n = 100,000) HELD: full score N2 2.0, H 152.0, N 52.4, positive control 252.8; N2 lowest in 10/10 seeds; N2 errors on reward and done, all seeds: 0.
- Prediction a-score (a, 2 passengers, cap 1000, n = 100,000) HELD: full score N2 2.0, H 54.7, N 21.5, positive control 93.7; N2 lowest in 10/10 seeds; N2 errors on reward and done, all seeds: 0.
- Prediction a-score (b, 2 passengers, whole run) HELD: full score N2 2.0, H 1846.7, N 1835.9, positive control 281.8; N2 lowest in 10/10 seeds; N2 errors on reward and done, all seeds: 0.
- Prediction a-score (a, 3 passengers, cap 50, n = 100,000) HELD: full score N2 2.0, H 393.8, N 79.6, positive control 548.8; N2 lowest in 10/10 seeds; N2 errors on reward and done, all seeds: 0.
- Prediction a-score (a, 3 passengers, cap 1000, n = 100,000) HELD: full score N2 2.0, H 119.7, N 28.1, positive control 168.9; N2 lowest in 10/10 seeds; N2 errors on reward and done, all seeds: 0.
- Prediction a-score (b, 3 passengers, whole run) HELD: full score N2 2.0, H 2131.1, N 2085.3, positive control 343.9; N2 lowest in 10/10 seeds; N2 errors on reward and done, all seeds: 0.

