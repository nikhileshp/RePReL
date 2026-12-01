# E0 tables

Run: git hash `183ff66`; command `uv run python scripts/data_driven_e0.py --out results/data_driven/e0 --workers 10 --seeds 10 --noisy-seeds 200 --hours 1.0`; seeds 0-9 (Noisy P1: 0-199); sizes [100, 300, 1000, 3000, 10000]; 1000 permutations; wall time 745.5 s; stopped by time limit: False.
Config: {"switches": "Switches(n=3)", "noisy": "Noisy(n=3)", "grabber_distinct": "Grabber(n_items=3, distinct=True)", "grabber_shared": "Grabber(n_items=3, distinct=False)"}; step cost -1.0, terminal reward 10.0; log seed numpy default_rng([seed, domain index, size index]).

## Verdicts

- P1a HELD: 0 conflicts on own targets in total.
- P1 (Noisy) HELD: no setting has its interval above 5%.
- P2 (deterministic) FAILED: not detected in every run at the largest n: ['grabber_distinct get failure on: others:count']; wrong blames on own targets: 0.
- P2 (Noisy): detection at the largest n in every run; other columns above 5% at: none.
- P3 class A (deterministic) HELD: 0 conflicts; runs with coverage 0: 0.
- P3 class C, own targets HELD: 0 conflicts. Class B, own targets: 0 conflicts.
- P3 (Noisy), own targets: settings above 5%: ['others:count, failure off, n=1000'].
- P4 HELD: 0 columns with an exception.
- P5 HELD: blames on reward or done for get: 0; unexplained conflicts in every run at the largest n: yes.
- P6 FAILED: 3834 blamed or jointly blamed conflicts on summary targets.

## Table 0. Lifted rows per log (true candidate, failure off; mean [95%] (min-max))

| domain | operator | n (ground steps) | lifted rows | trajectories |
|---|---|---|---|---|
| grabber_distinct | get | 100 | 96.5 [65.2, 130.2] (21-209) | 2.0 [2.0, 2.0] (2-2) |
| grabber_distinct | get | 300 | 209.6 [168.8, 251.4] (105-329) | 5.0 [5.0, 5.0] (5-5) |
| grabber_distinct | get | 1000 | 786.1 [697.6, 895.1] (660-1170) | 17.0 [17.0, 17.0] (17-17) |
| grabber_distinct | get | 3000 | 2513.2 [2359.0, 2685.9] (2221-3025) | 50.4 [50.1, 50.7] (50-51) |
| grabber_distinct | get | 10000 | 8324.3 [8071.9, 8508.5] (7310-8624) | 167.0 [167.0, 167.0] (167-167) |
| grabber_distinct | put | 100 | 62.5 [48.5, 75.1] (15-93) | 2.0 [2.0, 2.0] (2-2) |
| grabber_distinct | put | 300 | 209.1 [191.6, 225.6] (154-253) | 5.0 [5.0, 5.0] (5-5) |
| grabber_distinct | put | 1000 | 665.3 [619.2, 702.5] (512-727) | 17.0 [17.0, 17.0] (17-17) |
| grabber_distinct | put | 3000 | 1912.0 [1829.3, 1987.5] (1652-2090) | 50.4 [50.1, 50.7] (50-51) |
| grabber_distinct | put | 10000 | 6444.8 [6370.6, 6546.3] (6264-6844) | 167.0 [167.0, 167.0] (167-167) |
| grabber_shared | get | 100 | 110.0 [73.3, 149.5] (29-208) | 2.0 [2.0, 2.0] (2-2) |
| grabber_shared | get | 300 | 277.6 [229.9, 316.0] (136-341) | 5.1 [5.0, 5.3] (5-6) |
| grabber_shared | get | 1000 | 1000.4 [871.5, 1116.5] (609-1253) | 17.0 [17.0, 17.0] (17-17) |
| grabber_shared | get | 3000 | 3097.6 [2950.1, 3256.8] (2727-3602) | 50.2 [50.0, 50.5] (50-51) |
| grabber_shared | get | 10000 | 10019.1 [9766.0, 10306.9] (9472-10914) | 167.3 [167.0, 167.6] (167-168) |
| grabber_shared | put | 100 | 57.8 [42.8, 71.6] (14-86) | 2.0 [2.0, 2.0] (2-2) |
| grabber_shared | put | 300 | 180.2 [158.4, 202.9] (123-238) | 5.1 [5.0, 5.3] (5-6) |
| grabber_shared | put | 1000 | 599.3 [553.2, 647.2] (493-748) | 17.0 [17.0, 17.0] (17-17) |
| grabber_shared | put | 3000 | 1738.8 [1691.0, 1786.9] (1619-1868) | 50.2 [50.0, 50.5] (50-51) |
| grabber_shared | put | 10000 | 5941.1 [5790.3, 6066.9] (5427-6207) | 167.3 [167.0, 167.6] (167-168) |
| noisy | turn_on | 100 | 219.2 [209.7, 228.4] (190-244) | 2.7 [2.2, 3.3] (2-5) |
| noisy | turn_on | 300 | 660.8 [634.5, 690.6] (606-740) | 7.5 [7.0, 8.0] (6-9) |
| noisy | turn_on | 1000 | 2227.3 [2180.2, 2277.6] (2111-2377) | 22.9 [22.2, 23.6] (21-25) |
| noisy | turn_on | 3000 | 6629.1 [6546.6, 6703.2] (6346-6813) | 67.4 [65.8, 68.9] (63-71) |
| noisy | turn_on | 10000 | 22209.9 [22035.0, 22374.9] (21637-22634) | 225.3 [222.8, 227.6] (217-231) |
| switches | turn_on | 100 | 215.0 [207.0, 224.6] (197-248) | 2.6 [2.3, 2.9] (2-3) |
| switches | turn_on | 300 | 643.7 [629.8, 660.4] (615-700) | 8.6 [7.8, 9.4] (6-11) |
| switches | turn_on | 1000 | 2229.4 [2180.8, 2280.3] (2116-2368) | 25.3 [23.9, 26.8] (22-29) |
| switches | turn_on | 3000 | 6593.3 [6535.8, 6656.4] (6462-6796) | 73.4 [70.9, 75.8] (67-80) |
| switches | turn_on | 10000 | 22052.8 [21897.3, 22188.2] (21499-22421) | 249.8 [245.5, 255.1] (239-269) |

## Table 1. P1a: conflicts on own targets, true parents (deterministic)

| domain | operator | failure | n | conflicts | runs with a conflict |
|---|---|---|---|---|---|
| grabber_distinct | get | off | 100 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | get | off | 300 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | get | off | 1000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | get | off | 3000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | get | off | 10000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | get | on | 100 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | get | on | 300 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | get | on | 1000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | get | on | 3000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | get | on | 10000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | put | off | 100 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | put | off | 300 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | put | off | 1000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | put | off | 3000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | put | off | 10000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | put | on | 100 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | put | on | 300 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | put | on | 1000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | put | on | 3000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| grabber_distinct | put | on | 10000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| switches | turn_on | off | 100 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| switches | turn_on | off | 300 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| switches | turn_on | off | 1000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| switches | turn_on | off | 3000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| switches | turn_on | off | 10000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| switches | turn_on | on | 100 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| switches | turn_on | on | 300 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| switches | turn_on | on | 1000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| switches | turn_on | on | 3000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |
| switches | turn_on | on | 10000 | 0.0 [0.0, 0.0] (0-0) | 0/10 |

## Table 2. P1 on Noisy: tests with p < 0.05, true parents, own targets

| failure | n | seeds | tests | not applicable (thinned) | p<0.05 (thinned, primary) | not applicable (not thinned) | p<0.05 (not thinned) |
|---|---|---|---|---|---|---|---|
| off | 100 | 200 | 2400 | 2067 | 0/333 = 0.000 [0.000, 0.011] conservative | 1428 | 10/972 = 0.010 [0.005, 0.019] conservative |
| off | 300 | 200 | 2400 | 1518 | 4/882 = 0.005 [0.001, 0.012] conservative | 1238 | 33/1162 = 0.028 [0.020, 0.040] conservative |
| off | 1000 | 200 | 2400 | 1305 | 29/1095 = 0.026 [0.018, 0.038] conservative | 1200 | 56/1200 = 0.047 [0.035, 0.060] ok |
| off | 3000 | 200 | 2400 | 1208 | 31/1192 = 0.026 [0.018, 0.037] conservative | 1200 | 52/1200 = 0.043 [0.033, 0.056] ok |
| off | 10000 | 200 | 2400 | 1201 | 59/1199 = 0.049 [0.038, 0.063] ok | 1200 | 47/1200 = 0.039 [0.029, 0.052] ok |
| on | 100 | 200 | 2400 | 2057 | 0/343 = 0.000 [0.000, 0.011] conservative | 1428 | 10/972 = 0.010 [0.005, 0.019] conservative |
| on | 300 | 200 | 2400 | 1516 | 7/884 = 0.008 [0.003, 0.016] conservative | 1238 | 34/1162 = 0.029 [0.020, 0.041] conservative |
| on | 1000 | 200 | 2400 | 1297 | 26/1103 = 0.024 [0.015, 0.034] conservative | 1200 | 59/1200 = 0.049 [0.038, 0.063] ok |
| on | 3000 | 200 | 2400 | 1208 | 45/1192 = 0.038 [0.028, 0.050] ok | 1200 | 50/1200 = 0.042 [0.031, 0.055] ok |
| on | 10000 | 200 | 2400 | 1200 | 64/1200 = 0.053 [0.041, 0.068] ok | 1200 | 52/1200 = 0.043 [0.033, 0.056] ok |

### P-value histogram, thinned test (counts per bin of width 0.1)

| failure | n | 0.0-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.7 | 0.7-0.8 | 0.8-0.9 | 0.9-1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| off | 100 | 0 | 1 | 1 | 53 | 2 | 1 | 0 | 0 | 0 | 275 |
| off | 300 | 12 | 53 | 30 | 38 | 154 | 41 | 24 | 2 | 0 | 528 |
| off | 1000 | 65 | 85 | 72 | 101 | 106 | 63 | 155 | 28 | 32 | 388 |
| off | 3000 | 74 | 103 | 110 | 106 | 132 | 70 | 153 | 74 | 79 | 291 |
| off | 10000 | 122 | 109 | 107 | 90 | 108 | 125 | 111 | 134 | 104 | 189 |
| on | 100 | 0 | 0 | 5 | 47 | 2 | 0 | 0 | 0 | 0 | 289 |
| on | 300 | 15 | 41 | 30 | 46 | 171 | 54 | 20 | 5 | 0 | 502 |
| on | 1000 | 63 | 54 | 68 | 104 | 117 | 64 | 167 | 28 | 30 | 408 |
| on | 3000 | 92 | 98 | 107 | 117 | 125 | 73 | 139 | 69 | 95 | 277 |
| on | 10000 | 121 | 132 | 112 | 99 | 103 | 115 | 95 | 129 | 107 | 187 |

## Table 3. P2: one true parent removed (deterministic)

Detected = a `blamed` conflict whose only column is the removed parent. Cells: runs detected out of the seeds.

| domain | operator | failure | removed | n=100 | n=300 | n=1000 | n=3000 | n=10000 | smallest n with all | wrong blames, own targets | other blames, summary targets | other columns blamed alone |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| grabber_distinct | get | off | `at(X,Pos)` | 1/10 | 8/10 | 10/10 | 10/10 | 10/10 | 1000 | 0 | 0 | - |
| grabber_distinct | get | off | `at(hand,Pos)` | 8/10 | 10/10 | 10/10 | 10/10 | 10/10 | 300 | 0 | 0 | - |
| grabber_distinct | get | on | `at(X,Pos)` | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 100 | 0 | 0 | - |
| grabber_distinct | get | on | `at(hand,Pos)` | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 100 | 0 | 0 | - |
| grabber_distinct | get | on | `others:count` | 2/10 | 7/10 | 10/10 | 8/10 | 6/10 | 1000 | 0 | 0 | - |
| grabber_distinct | get | on | `others:on_agent_cell` | 1/10 | 8/10 | 10/10 | 10/10 | 10/10 | 1000 | 0 | 0 | - |
| grabber_distinct | put | off | `at(hand,Pos)` | 8/10 | 10/10 | 10/10 | 10/10 | 10/10 | 300 | 0 | 0 | - |
| grabber_distinct | put | on | `at(hand,Pos)` | 8/10 | 10/10 | 10/10 | 10/10 | 10/10 | 300 | 0 | 0 | - |
| switches | turn_on | off | `locked(S)` | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 100 | 0 | 0 | - |
| switches | turn_on | on | `locked(S)` | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 100 | 0 | 0 | - |

## Table 4. P2 on Noisy: `locked(S)` removed

| failure | n | detected (thinned) | other columns p<0.05 (thinned) | detected (not thinned) | other columns p<0.05 (not thinned) |
|---|---|---|---|---|---|
| off | 100 | 0/10 | 0/22 = 0.000 [0.000, 0.154] ok | 7/10 | 4/54 = 0.074 [0.021, 0.179] ok |
| off | 300 | 1/10 | 0/42 = 0.000 [0.000, 0.084] ok | 10/10 | 5/60 = 0.083 [0.028, 0.184] ok |
| off | 1000 | 10/10 | 1/56 = 0.018 [0.000, 0.096] ok | 10/10 | 10/60 = 0.167 [0.083, 0.285] ABOVE 5% |
| off | 3000 | 10/10 | 1/60 = 0.017 [0.000, 0.089] ok | 10/10 | 24/60 = 0.400 [0.276, 0.535] ABOVE 5% |
| off | 10000 | 10/10 | 1/60 = 0.017 [0.000, 0.089] ok | 10/10 | 28/60 = 0.467 [0.337, 0.600] ABOVE 5% |
| on | 100 | 0/10 | 0/23 = 0.000 [0.000, 0.148] ok | 7/10 | 2/54 = 0.037 [0.005, 0.127] ok |
| on | 300 | 0/10 | 1/52 = 0.019 [0.000, 0.103] ok | 10/10 | 3/60 = 0.050 [0.010, 0.139] ok |
| on | 1000 | 9/10 | 1/58 = 0.017 [0.000, 0.092] ok | 10/10 | 10/60 = 0.167 [0.083, 0.285] ABOVE 5% |
| on | 3000 | 10/10 | 1/60 = 0.017 [0.000, 0.089] ok | 10/10 | 24/60 = 0.400 [0.276, 0.535] ABOVE 5% |
| on | 10000 | 10/10 | 3/60 = 0.050 [0.010, 0.139] ok | 10/10 | 28/60 = 0.467 [0.337, 0.600] ABOVE 5% |

## Table 5A. P3 class A: own column that varies in scope (deterministic)

| domain | operator | failure | added | n | conflicts on own targets (runs) | coverage for reward, when masked |
|---|---|---|---|---|---|---|
| switches | turn_on | off | `dusty(S)` | 100 | 0 (0/10 runs) | 7.5 [6.4, 8.6] (5-10) |
| switches | turn_on | off | `dusty(S)` | 300 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | off | `dusty(S)` | 1000 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | off | `dusty(S)` | 3000 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | off | `dusty(S)` | 10000 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | on | `dusty(S)` | 100 | 0 (0/10 runs) | 7.5 [6.4, 8.6] (5-10) |
| switches | turn_on | on | `dusty(S)` | 300 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | on | `dusty(S)` | 1000 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | on | `dusty(S)` | 3000 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | on | `dusty(S)` | 10000 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |

## Table 5B. P3 class B: column constant in scope (see P4) (deterministic)

| domain | operator | failure | added | n | conflicts on own targets (runs) | coverage for reward, when masked |
|---|---|---|---|---|---|---|
| grabber_distinct | get | off | `at(m1,Pos)` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | off | `at(m1,Pos)` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | off | `at(m1,Pos)` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | off | `at(m1,Pos)` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | off | `at(m1,Pos)` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | off | `held(X)` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | off | `held(X)` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | off | `held(X)` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | off | `held(X)` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | off | `held(X)` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | off | `stored(X)` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | off | `stored(X)` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | off | `stored(X)` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | off | `stored(X)` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | off | `stored(X)` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | on | `at(m1,Pos)` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | on | `at(m1,Pos)` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | on | `at(m1,Pos)` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | on | `at(m1,Pos)` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | on | `at(m1,Pos)` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | on | `held(X)` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | on | `held(X)` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | on | `held(X)` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | on | `held(X)` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | on | `held(X)` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | on | `stored(X)` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | on | `stored(X)` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | on | `stored(X)` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | on | `stored(X)` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | on | `stored(X)` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `at(X,Pos)` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `at(X,Pos)` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `at(X,Pos)` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `at(X,Pos)` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `at(X,Pos)` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `at(m1,Pos)` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `at(m1,Pos)` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `at(m1,Pos)` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `at(m1,Pos)` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `at(m1,Pos)` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `held(X)` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `held(X)` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `held(X)` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `held(X)` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `held(X)` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `others:count` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `others:count` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `others:count` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `others:count` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `others:count` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `others:required` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `others:required` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `others:required` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `others:required` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `others:required` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `stored(X)` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `stored(X)` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `stored(X)` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `stored(X)` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `stored(X)` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `at(X,Pos)` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `at(X,Pos)` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `at(X,Pos)` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `at(X,Pos)` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `at(X,Pos)` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `at(m1,Pos)` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `at(m1,Pos)` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `at(m1,Pos)` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `at(m1,Pos)` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `at(m1,Pos)` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `held(X)` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `held(X)` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `held(X)` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `held(X)` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `held(X)` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `others:count` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `others:count` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `others:count` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `others:count` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `others:count` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `others:required` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `others:required` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `others:required` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `others:required` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `others:required` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `stored(X)` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `stored(X)` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `stored(X)` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `stored(X)` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `stored(X)` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| switches | turn_on | off | `on(S)` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| switches | turn_on | off | `on(S)` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| switches | turn_on | off | `on(S)` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| switches | turn_on | off | `on(S)` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| switches | turn_on | off | `on(S)` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| switches | turn_on | on | `on(S)` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| switches | turn_on | on | `on(S)` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| switches | turn_on | on | `on(S)` | 1000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| switches | turn_on | on | `on(S)` | 3000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| switches | turn_on | on | `on(S)` | 10000 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |

## Table 5C. P3 class C: summary column (own next value: see P6) (deterministic)

| domain | operator | failure | added | n | conflicts on own targets (runs) | coverage for reward, when masked |
|---|---|---|---|---|---|---|
| grabber_distinct | get | off | `others:count` | 100 | 0 (0/10 runs) | 0.3 [0.0, 0.9] (0-3) |
| grabber_distinct | get | off | `others:count` | 300 | 0 (0/10 runs) | 0.1 [0.0, 0.3] (0-1) |
| grabber_distinct | get | off | `others:count` | 1000 | 0 (0/10 runs) | 15.7 [11.1, 20.8] (6-32) |
| grabber_distinct | get | off | `others:count` | 3000 | 0 (0/10 runs) | 53.6 [49.5, 57.9] (43-65) |
| grabber_distinct | get | off | `others:count` | 10000 | 0 (0/10 runs) | 77.1 [75.4, 78.4] (71-80) |
| grabber_distinct | get | off | `others:on_agent_cell` | 100 | 0 (0/10 runs) | 0.1 [0.0, 0.3] (0-1) |
| grabber_distinct | get | off | `others:on_agent_cell` | 300 | 0 (0/10 runs) | 0.1 [0.0, 0.3] (0-1) |
| grabber_distinct | get | off | `others:on_agent_cell` | 1000 | 0 (0/10 runs) | 6.9 [4.4, 9.5] (0-14) |
| grabber_distinct | get | off | `others:on_agent_cell` | 3000 | 0 (0/10 runs) | 36.0 [32.0, 40.1] (27-45) |
| grabber_distinct | get | off | `others:on_agent_cell` | 10000 | 0 (0/10 runs) | 48.0 [48.0, 48.0] (48-48) |
| grabber_distinct | get | off | `others:required` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | off | `others:required` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | off | `others:required` | 1000 | 0 (0/10 runs) | 1.2 [0.4, 2.2] (0-5) |
| grabber_distinct | get | off | `others:required` | 3000 | 0 (0/10 runs) | 8.8 [6.0, 12.5] (4-22) |
| grabber_distinct | get | off | `others:required` | 10000 | 0 (0/10 runs) | 25.0 [22.6, 28.2] (21-37) |
| grabber_distinct | get | on | `others:required` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | on | `others:required` | 300 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | get | on | `others:required` | 1000 | 0 (0/10 runs) | 1.1 [0.2, 2.2] (0-5) |
| grabber_distinct | get | on | `others:required` | 3000 | 0 (0/10 runs) | 8.6 [6.0, 12.1] (4-21) |
| grabber_distinct | get | on | `others:required` | 10000 | 0 (0/10 runs) | 25.0 [22.7, 28.2] (21-37) |
| grabber_distinct | put | off | `others:on_agent_cell` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | off | `others:on_agent_cell` | 300 | 0 (0/10 runs) | 3.3 [1.5, 5.4] (0-10) |
| grabber_distinct | put | off | `others:on_agent_cell` | 1000 | 0 (0/10 runs) | 15.6 [15.2, 16.0] (14-16) |
| grabber_distinct | put | off | `others:on_agent_cell` | 3000 | 0 (0/10 runs) | 16.0 [16.0, 16.0] (16-16) |
| grabber_distinct | put | off | `others:on_agent_cell` | 10000 | 0 (0/10 runs) | 16.0 [16.0, 16.0] (16-16) |
| grabber_distinct | put | on | `others:on_agent_cell` | 100 | 0 (0/10 runs) | 0.0 [0.0, 0.0] (0-0) |
| grabber_distinct | put | on | `others:on_agent_cell` | 300 | 0 (0/10 runs) | 3.3 [1.5, 5.4] (0-10) |
| grabber_distinct | put | on | `others:on_agent_cell` | 1000 | 0 (0/10 runs) | 15.6 [15.2, 16.0] (14-16) |
| grabber_distinct | put | on | `others:on_agent_cell` | 3000 | 0 (0/10 runs) | 16.0 [16.0, 16.0] (16-16) |
| grabber_distinct | put | on | `others:on_agent_cell` | 10000 | 0 (0/10 runs) | 16.0 [16.0, 16.0] (16-16) |
| switches | turn_on | off | `others:count` | 100 | 0 (0/10 runs) | 6.6 [5.5, 7.5] (3-9) |
| switches | turn_on | off | `others:count` | 300 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | off | `others:count` | 1000 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | off | `others:count` | 3000 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | off | `others:count` | 10000 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | off | `others:required` | 100 | 0 (0/10 runs) | 1.6 [1.2, 2.0] (1-3) |
| switches | turn_on | off | `others:required` | 300 | 0 (0/10 runs) | 5.5 [4.8, 6.2] (4-7) |
| switches | turn_on | off | `others:required` | 1000 | 0 (0/10 runs) | 9.6 [9.2, 10.0] (8-10) |
| switches | turn_on | off | `others:required` | 3000 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | off | `others:required` | 10000 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | on | `others:count` | 100 | 0 (0/10 runs) | 6.6 [5.5, 7.6] (3-9) |
| switches | turn_on | on | `others:count` | 300 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | on | `others:count` | 1000 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | on | `others:count` | 3000 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | on | `others:count` | 10000 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | on | `others:required` | 100 | 0 (0/10 runs) | 1.6 [1.2, 2.0] (1-3) |
| switches | turn_on | on | `others:required` | 300 | 0 (0/10 runs) | 5.5 [4.8, 6.2] (4-7) |
| switches | turn_on | on | `others:required` | 1000 | 0 (0/10 runs) | 9.6 [9.1, 10.0] (8-10) |
| switches | turn_on | on | `others:required` | 3000 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |
| switches | turn_on | on | `others:required` | 10000 | 0 (0/10 runs) | 10.0 [10.0, 10.0] (10-10) |

## Table 6. P3 on Noisy: one non-parent added; rejections of the remaining masked columns

| class | added | failure | n | own targets p<0.05 (thinned) | summary targets p<0.05 (thinned, no threshold) | coverage for reward when masked (min-max) |
|---|---|---|---|---|---|---|
| A | `dusty(S)` | off | 100 | 0/15 = 0.000 [0.000, 0.218] ok | - | 5-9 |
| A | `dusty(S)` | off | 300 | 0/30 = 0.000 [0.000, 0.116] ok | - | 6-10 |
| A | `dusty(S)` | off | 1000 | 2/40 = 0.050 [0.006, 0.169] ok | - | 10-10 |
| A | `dusty(S)` | off | 3000 | 1/40 = 0.025 [0.001, 0.132] ok | - | 10-10 |
| A | `dusty(S)` | off | 10000 | 1/40 = 0.025 [0.001, 0.132] ok | - | 10-10 |
| A | `dusty(S)` | on | 100 | 0/16 = 0.000 [0.000, 0.206] ok | - | 5-9 |
| A | `dusty(S)` | on | 300 | 0/35 = 0.000 [0.000, 0.100] ok | - | 6-10 |
| A | `dusty(S)` | on | 1000 | 0/40 = 0.000 [0.000, 0.088] ok | - | 10-10 |
| A | `dusty(S)` | on | 3000 | 0/40 = 0.000 [0.000, 0.088] ok | - | 10-10 |
| A | `dusty(S)` | on | 10000 | 2/40 = 0.050 [0.006, 0.169] ok | - | 10-10 |
| B | `on(S)` | off | 100 | 0/31 = 0.000 [0.000, 0.112] ok | - | 0-0 |
| B | `on(S)` | off | 300 | 1/65 = 0.015 [0.000, 0.083] ok | - | 0-0 |
| B | `on(S)` | off | 1000 | 2/81 = 0.025 [0.003, 0.086] ok | - | 0-0 |
| B | `on(S)` | off | 3000 | 3/89 = 0.034 [0.007, 0.095] ok | - | 0-0 |
| B | `on(S)` | off | 10000 | 2/90 = 0.022 [0.003, 0.078] ok | - | 0-0 |
| B | `on(S)` | on | 100 | 0/29 = 0.000 [0.000, 0.119] ok | - | 0-0 |
| B | `on(S)` | on | 300 | 0/61 = 0.000 [0.000, 0.059] ok | - | 0-0 |
| B | `on(S)` | on | 1000 | 1/81 = 0.012 [0.000, 0.067] ok | - | 0-0 |
| B | `on(S)` | on | 3000 | 1/89 = 0.011 [0.000, 0.061] ok | - | 0-0 |
| B | `on(S)` | on | 10000 | 7/90 = 0.078 [0.032, 0.154] ok | - | 0-0 |
| C | `others:count` | off | 100 | 0/11 = 0.000 [0.000, 0.285] ok | 0/7 = 0.000 [0.000, 0.410] ok | 1-8 |
| C | `others:count` | off | 300 | 1/20 = 0.050 [0.001, 0.249] ok | 2/10 = 0.200 [0.025, 0.556] ok | 8-10 |
| C | `others:count` | off | 1000 | 5/20 = 0.250 [0.087, 0.491] ABOVE 5% | 2/10 = 0.200 [0.025, 0.556] ok | 10-10 |
| C | `others:count` | off | 3000 | 2/20 = 0.100 [0.012, 0.317] ok | 1/10 = 0.100 [0.003, 0.445] ok | 10-10 |
| C | `others:count` | off | 10000 | 0/20 = 0.000 [0.000, 0.168] ok | 1/10 = 0.100 [0.003, 0.445] ok | 10-10 |
| C | `others:count` | on | 100 | 0/9 = 0.000 [0.000, 0.336] ok | 0/5 = 0.000 [0.000, 0.522] ok | 1-8 |
| C | `others:count` | on | 300 | 0/20 = 0.000 [0.000, 0.168] ok | 0/10 = 0.000 [0.000, 0.308] ok | 8-10 |
| C | `others:count` | on | 1000 | 0/20 = 0.000 [0.000, 0.168] ok | 0/10 = 0.000 [0.000, 0.308] ok | 10-10 |
| C | `others:count` | on | 3000 | 0/20 = 0.000 [0.000, 0.168] ok | 1/10 = 0.100 [0.003, 0.445] ok | 10-10 |
| C | `others:count` | on | 10000 | 0/20 = 0.000 [0.000, 0.168] ok | 1/10 = 0.100 [0.003, 0.445] ok | 10-10 |
| C | `others:required` | off | 100 | 0/8 = 0.000 [0.000, 0.369] ok | 0/13 = 0.000 [0.000, 0.247] ok | 0-3 |
| C | `others:required` | off | 300 | 0/20 = 0.000 [0.000, 0.168] ok | 0/20 = 0.000 [0.000, 0.168] ok | 0-8 |
| C | `others:required` | off | 1000 | 2/20 = 0.100 [0.012, 0.317] ok | 2/20 = 0.100 [0.012, 0.317] ok | 9-10 |
| C | `others:required` | off | 3000 | 1/20 = 0.050 [0.001, 0.249] ok | 4/20 = 0.200 [0.057, 0.437] ABOVE 5% | 10-10 |
| C | `others:required` | off | 10000 | 0/20 = 0.000 [0.000, 0.168] ok | 0/20 = 0.000 [0.000, 0.168] ok | 10-10 |
| C | `others:required` | on | 100 | 0/11 = 0.000 [0.000, 0.285] ok | 0/12 = 0.000 [0.000, 0.265] ok | 0-3 |
| C | `others:required` | on | 300 | 0/20 = 0.000 [0.000, 0.168] ok | 0/20 = 0.000 [0.000, 0.168] ok | 0-8 |
| C | `others:required` | on | 1000 | 1/20 = 0.050 [0.001, 0.249] ok | 1/20 = 0.050 [0.001, 0.249] ok | 9-10 |
| C | `others:required` | on | 3000 | 0/20 = 0.000 [0.000, 0.168] ok | 0/20 = 0.000 [0.000, 0.168] ok | 10-10 |
| C | `others:required` | on | 10000 | 0/20 = 0.000 [0.000, 0.168] ok | 0/20 = 0.000 [0.000, 0.168] ok | 10-10 |

## Table 7. P4: columns constant in scope, wherever they are masked

| domain | operator | failure | column | checks | largest coverage | status counts |
|---|---|---|---|---|---|---|
| grabber_distinct | get | off | `at(m1,Pos)` | 400 | 0 | untested: 400 |
| grabber_distinct | get | off | `held(X)` | 400 | 0 | untested: 400 |
| grabber_distinct | get | off | `stored(X)` | 400 | 0 | untested: 400 |
| grabber_distinct | get | on | `at(m1,Pos)` | 400 | 0 | untested: 400 |
| grabber_distinct | get | on | `held(X)` | 400 | 0 | untested: 400 |
| grabber_distinct | get | on | `stored(X)` | 400 | 0 | untested: 400 |
| grabber_distinct | put | off | `at(X,Pos)` | 400 | 0 | untested: 400 |
| grabber_distinct | put | off | `at(m1,Pos)` | 400 | 0 | untested: 400 |
| grabber_distinct | put | off | `held(X)` | 400 | 0 | untested: 400 |
| grabber_distinct | put | off | `others:count` | 400 | 0 | untested: 400 |
| grabber_distinct | put | off | `others:required` | 400 | 0 | untested: 400 |
| grabber_distinct | put | off | `stored(X)` | 400 | 0 | untested: 400 |
| grabber_distinct | put | on | `at(X,Pos)` | 400 | 0 | untested: 400 |
| grabber_distinct | put | on | `at(m1,Pos)` | 400 | 0 | untested: 400 |
| grabber_distinct | put | on | `held(X)` | 400 | 0 | untested: 400 |
| grabber_distinct | put | on | `others:count` | 400 | 0 | untested: 400 |
| grabber_distinct | put | on | `others:required` | 400 | 0 | untested: 400 |
| grabber_distinct | put | on | `stored(X)` | 400 | 0 | untested: 400 |
| noisy | turn_on | off | `on(S)` | 250 | 0 | applicable tests: 0 |
| noisy | turn_on | on | `on(S)` | 250 | 0 | applicable tests: 0 |
| switches | turn_on | off | `on(S)` | 250 | 0 | untested: 250 |
| switches | turn_on | on | `on(S)` | 250 | 0 | untested: 250 |

## Table 8. P5: grabber_shared, true parents, conflicts on reward and done

| operator | failure | n | unexplained conflicts | runs with one | blamed (all runs) | jointly blamed (all runs) | columns blamed |
|---|---|---|---|---|---|---|---|
| get | off | 100 | 2.4 [1.6, 3.2] (0-4) | 9/10 | 0 | 0 | - |
| get | off | 300 | 3.0 [1.8, 4.4] (0-6) | 9/10 | 0 | 0 | - |
| get | off | 1000 | 8.4 [7.4, 9.4] (6-12) | 10/10 | 0 | 0 | - |
| get | off | 3000 | 13.0 [11.0, 14.6] (6-16) | 10/10 | 0 | 0 | - |
| get | off | 10000 | 16.0 [16.0, 16.0] (16-16) | 10/10 | 0 | 0 | - |
| get | on | 100 | 2.4 [1.6, 3.2] (0-4) | 9/10 | 0 | 0 | - |
| get | on | 300 | 3.0 [1.8, 4.4] (0-6) | 9/10 | 0 | 0 | - |
| get | on | 1000 | 8.4 [7.4, 9.6] (6-12) | 10/10 | 0 | 0 | - |
| get | on | 3000 | 13.0 [11.0, 14.6] (6-16) | 10/10 | 0 | 0 | - |
| get | on | 10000 | 16.0 [16.0, 16.0] (16-16) | 10/10 | 0 | 0 | - |
| put | off | 100 | 0.0 [0.0, 0.0] (0-0) | 0/10 | 0 | 0 | - |
| put | off | 300 | 0.0 [0.0, 0.0] (0-0) | 0/10 | 0 | 0 | - |
| put | off | 1000 | 0.0 [0.0, 0.0] (0-0) | 0/10 | 0 | 0 | - |
| put | off | 3000 | 0.0 [0.0, 0.0] (0-0) | 0/10 | 0 | 0 | - |
| put | off | 10000 | 0.0 [0.0, 0.0] (0-0) | 0/10 | 0 | 0 | - |
| put | on | 100 | 0.0 [0.0, 0.0] (0-0) | 0/10 | 0 | 0 | - |
| put | on | 300 | 0.0 [0.0, 0.0] (0-0) | 0/10 | 0 | 0 | - |
| put | on | 1000 | 0.0 [0.0, 0.0] (0-0) | 0/10 | 0 | 0 | - |
| put | on | 3000 | 0.0 [0.0, 0.0] (0-0) | 0/10 | 0 | 0 | - |
| put | on | 10000 | 0.0 [0.0, 0.0] (0-0) | 0/10 | 0 | 0 | - |

## Table 9. P6: conflicts on the next value of a kept summary column

True and added candidates. Counts are summed over the seeds; in brackets the number of runs.

| domain | operator | failure | candidate | summary target | n | not explained | blamed | jointly blamed | columns blamed |
|---|---|---|---|---|---|---|---|---|---|
| grabber_distinct | get | off | added `others:count` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:count` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:count` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:count` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:count` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:count` | `next:others:on_agent_cell` | 100 | 5 (3/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:count` | `next:others:on_agent_cell` | 300 | 23 (8/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:count` | `next:others:on_agent_cell` | 1000 | 152 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:count` | `next:others:on_agent_cell` | 3000 | 343 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:count` | `next:others:on_agent_cell` | 10000 | 400 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:on_agent_cell` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:on_agent_cell` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:on_agent_cell` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:on_agent_cell` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:on_agent_cell` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:on_agent_cell` | `next:others:on_agent_cell` | 100 | 5 (3/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:on_agent_cell` | `next:others:on_agent_cell` | 300 | 23 (8/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:on_agent_cell` | `next:others:on_agent_cell` | 1000 | 152 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:on_agent_cell` | `next:others:on_agent_cell` | 3000 | 343 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:on_agent_cell` | `next:others:on_agent_cell` | 10000 | 400 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:required` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:required` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:required` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:required` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:required` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:required` | `next:others:on_agent_cell` | 100 | 5 (3/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:required` | `next:others:on_agent_cell` | 300 | 23 (8/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:required` | `next:others:on_agent_cell` | 1000 | 152 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:required` | `next:others:on_agent_cell` | 3000 | 343 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:required` | `next:others:on_agent_cell` | 10000 | 400 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | off | added `others:required` | `next:others:required` | 100 | 0 (0/10) | 0 (0/10) | 6 (2/10) | others:required & others:count (jointly blamed) |
| grabber_distinct | get | off | added `others:required` | `next:others:required` | 300 | 0 (0/10) | 0 (0/10) | 20 (4/10) | others:required & others:count (jointly blamed) |
| grabber_distinct | get | off | added `others:required` | `next:others:required` | 1000 | 0 (0/10) | 0 (0/10) | 123 (9/10) | others:required & others:count (jointly blamed) |
| grabber_distinct | get | off | added `others:required` | `next:others:required` | 3000 | 0 (0/10) | 0 (0/10) | 334 (10/10) | others:required & others:count (jointly blamed) |
| grabber_distinct | get | off | added `others:required` | `next:others:required` | 10000 | 0 (0/10) | 0 (0/10) | 512 (10/10) | others:required & others:count (jointly blamed) |
| grabber_distinct | get | on | added `at(m1,Pos)` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `at(m1,Pos)` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `at(m1,Pos)` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `at(m1,Pos)` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `at(m1,Pos)` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `at(m1,Pos)` | `next:others:on_agent_cell` | 100 | 5 (3/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `at(m1,Pos)` | `next:others:on_agent_cell` | 300 | 23 (8/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `at(m1,Pos)` | `next:others:on_agent_cell` | 1000 | 152 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `at(m1,Pos)` | `next:others:on_agent_cell` | 3000 | 343 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `at(m1,Pos)` | `next:others:on_agent_cell` | 10000 | 400 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `held(X)` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `held(X)` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `held(X)` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `held(X)` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `held(X)` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `held(X)` | `next:others:on_agent_cell` | 100 | 5 (3/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `held(X)` | `next:others:on_agent_cell` | 300 | 23 (8/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `held(X)` | `next:others:on_agent_cell` | 1000 | 152 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `held(X)` | `next:others:on_agent_cell` | 3000 | 343 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `held(X)` | `next:others:on_agent_cell` | 10000 | 400 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `others:required` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `others:required` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `others:required` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `others:required` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `others:required` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `others:required` | `next:others:on_agent_cell` | 100 | 5 (3/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `others:required` | `next:others:on_agent_cell` | 300 | 23 (8/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `others:required` | `next:others:on_agent_cell` | 1000 | 152 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `others:required` | `next:others:on_agent_cell` | 3000 | 343 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `others:required` | `next:others:on_agent_cell` | 10000 | 400 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `others:required` | `next:others:required` | 100 | 0 (0/10) | 0 (0/10) | 6 (2/10) | others:required & others:count (jointly blamed) |
| grabber_distinct | get | on | added `others:required` | `next:others:required` | 300 | 0 (0/10) | 0 (0/10) | 20 (4/10) | others:required & others:count (jointly blamed) |
| grabber_distinct | get | on | added `others:required` | `next:others:required` | 1000 | 0 (0/10) | 0 (0/10) | 123 (9/10) | others:required & others:count (jointly blamed) |
| grabber_distinct | get | on | added `others:required` | `next:others:required` | 3000 | 0 (0/10) | 0 (0/10) | 334 (10/10) | others:required & others:count (jointly blamed) |
| grabber_distinct | get | on | added `others:required` | `next:others:required` | 10000 | 0 (0/10) | 0 (0/10) | 512 (10/10) | others:required & others:count (jointly blamed) |
| grabber_distinct | get | on | added `stored(X)` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `stored(X)` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `stored(X)` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `stored(X)` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `stored(X)` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `stored(X)` | `next:others:on_agent_cell` | 100 | 5 (3/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `stored(X)` | `next:others:on_agent_cell` | 300 | 23 (8/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `stored(X)` | `next:others:on_agent_cell` | 1000 | 152 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `stored(X)` | `next:others:on_agent_cell` | 3000 | 343 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | added `stored(X)` | `next:others:on_agent_cell` | 10000 | 400 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | true | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | true | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | true | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | true | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | true | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | true | `next:others:on_agent_cell` | 100 | 5 (3/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | true | `next:others:on_agent_cell` | 300 | 23 (8/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | true | `next:others:on_agent_cell` | 1000 | 152 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | true | `next:others:on_agent_cell` | 3000 | 343 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | get | on | true | `next:others:on_agent_cell` | 10000 | 400 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | off | added `others:count` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | off | added `others:count` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | off | added `others:count` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | off | added `others:count` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | off | added `others:count` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | off | added `others:on_agent_cell` | `next:others:on_agent_cell` | 100 | 11 (4/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | off | added `others:on_agent_cell` | `next:others:on_agent_cell` | 300 | 54 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | off | added `others:on_agent_cell` | `next:others:on_agent_cell` | 1000 | 125 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | off | added `others:on_agent_cell` | `next:others:on_agent_cell` | 3000 | 130 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | off | added `others:on_agent_cell` | `next:others:on_agent_cell` | 10000 | 130 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | off | added `others:required` | `next:others:required` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | off | added `others:required` | `next:others:required` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | off | added `others:required` | `next:others:required` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | off | added `others:required` | `next:others:required` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | off | added `others:required` | `next:others:required` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | on | added `others:count` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | on | added `others:count` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | on | added `others:count` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | on | added `others:count` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | on | added `others:count` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | on | added `others:on_agent_cell` | `next:others:on_agent_cell` | 100 | 11 (4/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | on | added `others:on_agent_cell` | `next:others:on_agent_cell` | 300 | 54 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | on | added `others:on_agent_cell` | `next:others:on_agent_cell` | 1000 | 125 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | on | added `others:on_agent_cell` | `next:others:on_agent_cell` | 3000 | 130 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | on | added `others:on_agent_cell` | `next:others:on_agent_cell` | 10000 | 130 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | on | added `others:required` | `next:others:required` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | on | added `others:required` | `next:others:required` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | on | added `others:required` | `next:others:required` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | on | added `others:required` | `next:others:required` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_distinct | put | on | added `others:required` | `next:others:required` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `at(m1,Pos)` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `at(m1,Pos)` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `at(m1,Pos)` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `at(m1,Pos)` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `at(m1,Pos)` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `at(m1,Pos)` | `next:others:on_agent_cell` | 100 | 12 (9/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `at(m1,Pos)` | `next:others:on_agent_cell` | 300 | 54 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `at(m1,Pos)` | `next:others:on_agent_cell` | 1000 | 281 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `at(m1,Pos)` | `next:others:on_agent_cell` | 3000 | 682 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `at(m1,Pos)` | `next:others:on_agent_cell` | 10000 | 968 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `held(X)` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `held(X)` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `held(X)` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `held(X)` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `held(X)` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `held(X)` | `next:others:on_agent_cell` | 100 | 12 (9/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `held(X)` | `next:others:on_agent_cell` | 300 | 54 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `held(X)` | `next:others:on_agent_cell` | 1000 | 281 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `held(X)` | `next:others:on_agent_cell` | 3000 | 682 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `held(X)` | `next:others:on_agent_cell` | 10000 | 968 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `others:required` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `others:required` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `others:required` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `others:required` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `others:required` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `others:required` | `next:others:on_agent_cell` | 100 | 12 (9/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `others:required` | `next:others:on_agent_cell` | 300 | 54 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `others:required` | `next:others:on_agent_cell` | 1000 | 281 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `others:required` | `next:others:on_agent_cell` | 3000 | 682 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `others:required` | `next:others:on_agent_cell` | 10000 | 968 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `others:required` | `next:others:required` | 100 | 0 (0/10) | 0 (0/10) | 7 (3/10) | others:required & others:count (jointly blamed) |
| grabber_shared | get | off | added `others:required` | `next:others:required` | 300 | 0 (0/10) | 0 (0/10) | 63 (9/10) | others:required & others:count (jointly blamed) |
| grabber_shared | get | off | added `others:required` | `next:others:required` | 1000 | 0 (0/10) | 0 (0/10) | 82 (8/10) | others:required & others:count (jointly blamed) |
| grabber_shared | get | off | added `others:required` | `next:others:required` | 3000 | 0 (0/10) | 0 (0/10) | 233 (10/10) | others:required & others:count (jointly blamed) |
| grabber_shared | get | off | added `others:required` | `next:others:required` | 10000 | 0 (0/10) | 0 (0/10) | 534 (10/10) | others:required & others:count (jointly blamed) |
| grabber_shared | get | off | added `stored(X)` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `stored(X)` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `stored(X)` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `stored(X)` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `stored(X)` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `stored(X)` | `next:others:on_agent_cell` | 100 | 12 (9/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `stored(X)` | `next:others:on_agent_cell` | 300 | 54 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `stored(X)` | `next:others:on_agent_cell` | 1000 | 281 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `stored(X)` | `next:others:on_agent_cell` | 3000 | 682 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | added `stored(X)` | `next:others:on_agent_cell` | 10000 | 968 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | true | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | true | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | true | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | true | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | true | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | true | `next:others:on_agent_cell` | 100 | 12 (9/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | true | `next:others:on_agent_cell` | 300 | 54 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | true | `next:others:on_agent_cell` | 1000 | 281 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | true | `next:others:on_agent_cell` | 3000 | 682 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | off | true | `next:others:on_agent_cell` | 10000 | 968 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `at(m1,Pos)` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `at(m1,Pos)` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `at(m1,Pos)` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `at(m1,Pos)` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `at(m1,Pos)` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `at(m1,Pos)` | `next:others:on_agent_cell` | 100 | 12 (9/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `at(m1,Pos)` | `next:others:on_agent_cell` | 300 | 54 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `at(m1,Pos)` | `next:others:on_agent_cell` | 1000 | 281 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `at(m1,Pos)` | `next:others:on_agent_cell` | 3000 | 682 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `at(m1,Pos)` | `next:others:on_agent_cell` | 10000 | 968 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `held(X)` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `held(X)` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `held(X)` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `held(X)` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `held(X)` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `held(X)` | `next:others:on_agent_cell` | 100 | 12 (9/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `held(X)` | `next:others:on_agent_cell` | 300 | 54 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `held(X)` | `next:others:on_agent_cell` | 1000 | 281 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `held(X)` | `next:others:on_agent_cell` | 3000 | 682 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `held(X)` | `next:others:on_agent_cell` | 10000 | 968 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `others:required` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `others:required` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `others:required` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `others:required` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `others:required` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `others:required` | `next:others:on_agent_cell` | 100 | 12 (9/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `others:required` | `next:others:on_agent_cell` | 300 | 54 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `others:required` | `next:others:on_agent_cell` | 1000 | 281 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `others:required` | `next:others:on_agent_cell` | 3000 | 682 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `others:required` | `next:others:on_agent_cell` | 10000 | 968 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `others:required` | `next:others:required` | 100 | 0 (0/10) | 0 (0/10) | 7 (3/10) | others:required & others:count (jointly blamed) |
| grabber_shared | get | on | added `others:required` | `next:others:required` | 300 | 0 (0/10) | 0 (0/10) | 63 (9/10) | others:required & others:count (jointly blamed) |
| grabber_shared | get | on | added `others:required` | `next:others:required` | 1000 | 0 (0/10) | 0 (0/10) | 82 (8/10) | others:required & others:count (jointly blamed) |
| grabber_shared | get | on | added `others:required` | `next:others:required` | 3000 | 0 (0/10) | 0 (0/10) | 233 (10/10) | others:required & others:count (jointly blamed) |
| grabber_shared | get | on | added `others:required` | `next:others:required` | 10000 | 0 (0/10) | 0 (0/10) | 534 (10/10) | others:required & others:count (jointly blamed) |
| grabber_shared | get | on | added `stored(X)` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `stored(X)` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `stored(X)` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `stored(X)` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `stored(X)` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `stored(X)` | `next:others:on_agent_cell` | 100 | 12 (9/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `stored(X)` | `next:others:on_agent_cell` | 300 | 54 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `stored(X)` | `next:others:on_agent_cell` | 1000 | 281 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `stored(X)` | `next:others:on_agent_cell` | 3000 | 682 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | added `stored(X)` | `next:others:on_agent_cell` | 10000 | 968 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | true | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | true | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | true | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | true | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | true | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | true | `next:others:on_agent_cell` | 100 | 12 (9/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | true | `next:others:on_agent_cell` | 300 | 54 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | true | `next:others:on_agent_cell` | 1000 | 281 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | true | `next:others:on_agent_cell` | 3000 | 682 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | get | on | true | `next:others:on_agent_cell` | 10000 | 968 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | off | added `others:count` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | off | added `others:count` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | off | added `others:count` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | off | added `others:count` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | off | added `others:count` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | off | added `others:on_agent_cell` | `next:others:on_agent_cell` | 100 | 4 (4/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | off | added `others:on_agent_cell` | `next:others:on_agent_cell` | 300 | 66 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | off | added `others:on_agent_cell` | `next:others:on_agent_cell` | 1000 | 117 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | off | added `others:on_agent_cell` | `next:others:on_agent_cell` | 3000 | 130 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | off | added `others:on_agent_cell` | `next:others:on_agent_cell` | 10000 | 130 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | off | added `others:required` | `next:others:required` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | off | added `others:required` | `next:others:required` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | off | added `others:required` | `next:others:required` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | off | added `others:required` | `next:others:required` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | off | added `others:required` | `next:others:required` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | on | added `others:count` | `next:others:count` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | on | added `others:count` | `next:others:count` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | on | added `others:count` | `next:others:count` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | on | added `others:count` | `next:others:count` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | on | added `others:count` | `next:others:count` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | on | added `others:on_agent_cell` | `next:others:on_agent_cell` | 100 | 4 (4/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | on | added `others:on_agent_cell` | `next:others:on_agent_cell` | 300 | 66 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | on | added `others:on_agent_cell` | `next:others:on_agent_cell` | 1000 | 117 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | on | added `others:on_agent_cell` | `next:others:on_agent_cell` | 3000 | 130 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | on | added `others:on_agent_cell` | `next:others:on_agent_cell` | 10000 | 130 (10/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | on | added `others:required` | `next:others:required` | 100 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | on | added `others:required` | `next:others:required` | 300 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | on | added `others:required` | `next:others:required` | 1000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | on | added `others:required` | `next:others:required` | 3000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| grabber_shared | put | on | added `others:required` | `next:others:required` | 10000 | 0 (0/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | off | added `others:count` | `next:others:count` | 100 | 53 (10/10) | 1 (1/10) | 0 (0/10) | locked(S) (blamed) |
| switches | turn_on | off | added `others:count` | `next:others:count` | 300 | 72 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | off | added `others:count` | `next:others:count` | 1000 | 80 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | off | added `others:count` | `next:others:count` | 3000 | 80 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | off | added `others:count` | `next:others:count` | 10000 | 80 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | off | added `others:required` | `next:others:count` | 100 | 53 (10/10) | 1 (1/10) | 0 (0/10) | locked(S) (blamed) |
| switches | turn_on | off | added `others:required` | `next:others:count` | 300 | 72 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | off | added `others:required` | `next:others:count` | 1000 | 80 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | off | added `others:required` | `next:others:count` | 3000 | 80 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | off | added `others:required` | `next:others:count` | 10000 | 80 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | off | added `others:required` | `next:others:required` | 100 | 25 (10/10) | 0 (0/10) | 1 (1/10) | locked(S) & dusty(S) (jointly blamed) |
| switches | turn_on | off | added `others:required` | `next:others:required` | 300 | 38 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | off | added `others:required` | `next:others:required` | 1000 | 40 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | off | added `others:required` | `next:others:required` | 3000 | 40 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | off | added `others:required` | `next:others:required` | 10000 | 40 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | on | added `others:count` | `next:others:count` | 100 | 53 (10/10) | 1 (1/10) | 0 (0/10) | locked(S) (blamed) |
| switches | turn_on | on | added `others:count` | `next:others:count` | 300 | 72 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | on | added `others:count` | `next:others:count` | 1000 | 80 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | on | added `others:count` | `next:others:count` | 3000 | 80 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | on | added `others:count` | `next:others:count` | 10000 | 80 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | on | added `others:required` | `next:others:count` | 100 | 53 (10/10) | 1 (1/10) | 0 (0/10) | locked(S) (blamed) |
| switches | turn_on | on | added `others:required` | `next:others:count` | 300 | 72 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | on | added `others:required` | `next:others:count` | 1000 | 80 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | on | added `others:required` | `next:others:count` | 3000 | 80 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | on | added `others:required` | `next:others:count` | 10000 | 80 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | on | added `others:required` | `next:others:required` | 100 | 25 (10/10) | 0 (0/10) | 1 (1/10) | locked(S) & dusty(S) (jointly blamed) |
| switches | turn_on | on | added `others:required` | `next:others:required` | 300 | 38 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | on | added `others:required` | `next:others:required` | 1000 | 40 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | on | added `others:required` | `next:others:required` | 3000 | 40 (10/10) | 0 (0/10) | 0 (0/10) | - |
| switches | turn_on | on | added `others:required` | `next:others:required` | 10000 | 40 (10/10) | 0 (0/10) | 0 (0/10) | - |

