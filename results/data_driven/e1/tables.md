# E1 tables

Run: git hash `87131d7`; command `uv run python scripts/data_driven_e1.py --workers 11`; config `reprel/configs/taxi_reprel_dfoci.yaml`; seeds 0-9; passengers [2, 3]; source (a) 100,000 steps at caps [50, 1000]; source (b) 1,000,000 steps; 1000 permutations, 5 draws; wall time 1621.1 s; stopped by time limit: False; task errors: 0.
Records: {'a': 40, 'b': 40, 'simulator': 2}. Training runs took 108 to 132 s each.
Logs: numpy default_rng([seed, passengers, cap]). Training: seed_everything(seed), evaluation seed_everything(seed + 10007). Tests: numpy default_rng([source, passengers, cap or failure, seed, ..., selection, candidate, target]).
Answer key: `truth/truth.json`, git hash `2065cb8`.

## Verdicts

- P1 (2 passengers, cap 50) HELD: a V* cell with support two within 100,000 steps in 10/10 seeds.
- P1 (2 passengers, cap 1000) HELD: a V* cell with support two within 100,000 steps in 10/10 seeds.
- P1 (3 passengers, cap 50) HELD: a V* cell with support two within 100,000 steps in 10/10 seeds.
- P1 (3 passengers, cap 1000) HELD: a V* cell with support two within 100,000 steps in 10/10 seeds.
- GATE (2 passengers) NOT PASSED: source (b), failure on, recall with support two at the end of the run 0.55 [0.51, 0.59] (0.42-0.67); with any support 0.85 [0.81, 0.89] (0.75-0.92); seeds reaching 0.8: 0/10 (two), 8/10 (any).
- P2 (2 passengers): early FAILED (recall with support two from the first third alone 0.54 [0.50, 0.58] (0.42-0.67)); rarely late HELD (rows in V* cells: first third 4876, last third 78, summed over seeds).
- GATE (3 passengers) PASSED: source (b), failure on, recall with support two at the end of the run 1.00 [1.00, 1.00] (1.00-1.00); with any support 1.00 [1.00, 1.00] (1.00-1.00); seeds reaching 0.8: 10/10 (two), 10/10 (any).
- P2 (3 passengers): early HELD (recall with support two from the first third alone 1.00 [1.00, 1.00] (1.00-1.00)); rarely late HELD (rows in V* cells: first third 5898, last third 128, summed over seeds).
- P3, negative control N, in-scope rows, source (a): FAILED (0 cells with two outcomes, 412 blames, 0 unexplained profiles, 0 loop additions on own targets, 4 blames with dest(P); 400 checks). The blames: `next:at(P,Location)` blames `at(taxi,Location) & dest(P,Location)`: 4; `next:at(P,Location)` blames `at(taxi,Location) & others:count`: 8; `next:at(P,Location)` blames `at(taxi,Location) & others:required & others:count`: 4; `next:at(P,Location)` blames `at(taxi,Location)`: 396.
- P3, negative control N, in-scope rows, source (b): FAILED (0 cells with two outcomes, 160 blames, 0 unexplained profiles, 0 loop additions on own targets, 0 blames with dest(P); 160 checks). The blames: `next:at(P,Location)` blames `at(taxi,Location)`: 160.
- P5, H with failure off, in-scope rows, source (a): HELD (0 cells with two outcomes; 200 checks).
- P5, H with failure off, in-scope rows, source (b): HELD (0 cells with two outcomes; 80 checks).
- N-out, failure off, table of all rows (source (b)), source (b): FAILED (65 cells with two outcomes, 252 blames, 0 unexplained profiles, 0 loop additions on own targets, 50 blames with dest(P); 80 checks). The blames: `done` blames `dest(P,Location) & delivered(P) & others:on_agent_cell`: 2; `done` blames `dest(P,Location) & delivered(P)`: 23; `next:at(P,Location)` blames `at(taxi,Location)`: 80; `next:at(P,Location)` blames `others:in_taxi`: 61; `next:in(P,taxi)` blames `others:in_taxi`: 61; `reward` blames `dest(P,Location) & delivered(P) & others:on_agent_cell`: 2; `reward` blames `dest(P,Location) & delivered(P)`: 23.
- P4 (dest(P) under H) HELD: 0 exceptions (blamed alone with support two, added by the loop, or coverage 0 at the largest n).
- P6 (in(P,taxi) under H, in-scope rows) HELD: `untested (constant in scope)` in 560/560 checks.
- P3, positive control (2 passengers) HELD: found with support two within 10,000 steps at cap 50 in 10/10 seeds.
- P7 (2 passengers) HELD: at(P,Location) blamed alone with support two at n = 100,000, cap 50, in 10/10 seeds.
- P3, positive control (3 passengers) HELD: found with support two within 10,000 steps at cap 50 in 10/10 seeds.
- P7 (3 passengers) HELD: at(P,Location) blamed alone with support two at n = 100,000, cap 50, in 10/10 seeds.
- H against H-json: cells and first steps differ in 0/560 checks; 4 kinds of blame are present under one candidate only (Table 13).
- P8 (a, 2 passengers, cap 50, n = 100,000): N better than H HELD (mean 52.4 against 152.0; 10/10 seeds); positive control worst HELD (mean 252.8; 10/10 seeds).
- P8 (a, 2 passengers, cap 1000, n = 100,000): N better than H HELD (mean 21.5 against 54.7; 10/10 seeds); positive control worst HELD (mean 93.7; 10/10 seeds).
- P8 (b, 2 passengers, whole run): N better than H HELD (mean 1835.9 against 1846.7; 10/10 seeds); positive control worst FAILED (mean 281.8; 0/10 seeds).
- P8 (a, 3 passengers, cap 50, n = 100,000): N better than H HELD (mean 79.6 against 393.8; 10/10 seeds); positive control worst HELD (mean 548.8; 10/10 seeds).
- P8 (a, 3 passengers, cap 1000, n = 100,000): N better than H HELD (mean 28.1 against 119.7; 10/10 seeds); positive control worst HELD (mean 168.9; 10/10 seeds).
- P8 (b, 3 passengers, whole run): N better than H HELD (mean 2085.3 against 2131.1; 10/10 seeds); positive control worst FAILED (mean 343.9; 0/10 seeds).

## Table 1. Source (a), failure on: recall(n) of the hand-written set H

V* = 12 cells. `any` = two outcomes seen; `two` = with support of at least two. Values at different n of one seed are not independent.

| passengers | cap | n | recall, any | recall, two | seeds with recall (two) >= 0.8 |
|---|---|---|---|---|---|
| 2 | 50 | 1,000 | 0.07 [0.03, 0.13] (0.00-0.25) | 0.01 [0.00, 0.03] (0.00-0.08) | 0/10 |
| 2 | 50 | 3,000 | 0.33 [0.25, 0.42] (0.17-0.58) | 0.08 [0.05, 0.12] (0.00-0.25) | 0/10 |
| 2 | 50 | 10,000 | 0.87 [0.81, 0.93] (0.75-1.00) | 0.59 [0.55, 0.64] (0.50-0.75) | 0/10 |
| 2 | 50 | 30,000 | 1.00 [1.00, 1.00] (1.00-1.00) | 0.97 [0.94, 0.99] (0.92-1.00) | 10/10 |
| 2 | 50 | 100,000 | 1.00 [1.00, 1.00] (1.00-1.00) | 1.00 [1.00, 1.00] (1.00-1.00) | 10/10 |
| 2 | 1000 | 1,000 | 0.00 [0.00, 0.00] (0.00-0.00) | 0.00 [0.00, 0.00] (0.00-0.00) | 0/10 |
| 2 | 1000 | 3,000 | 0.06 [0.03, 0.09] (0.00-0.17) | 0.00 [0.00, 0.00] (0.00-0.00) | 0/10 |
| 2 | 1000 | 10,000 | 0.40 [0.37, 0.44] (0.33-0.50) | 0.04 [0.01, 0.07] (0.00-0.17) | 0/10 |
| 2 | 1000 | 30,000 | 0.86 [0.81, 0.91] (0.75-1.00) | 0.60 [0.55, 0.66] (0.50-0.75) | 0/10 |
| 2 | 1000 | 100,000 | 1.00 [1.00, 1.00] (1.00-1.00) | 1.00 [1.00, 1.00] (1.00-1.00) | 10/10 |
| 3 | 50 | 1,000 | 0.13 [0.03, 0.25] (0.00-0.58) | 0.00 [0.00, 0.00] (0.00-0.00) | 0/10 |
| 3 | 50 | 3,000 | 0.57 [0.43, 0.72] (0.25-1.00) | 0.14 [0.06, 0.23] (0.00-0.42) | 0/10 |
| 3 | 50 | 10,000 | 0.96 [0.89, 1.00] (0.67-1.00) | 0.82 [0.72, 0.93] (0.50-1.00) | 5/10 |
| 3 | 50 | 30,000 | 1.00 [1.00, 1.00] (1.00-1.00) | 1.00 [1.00, 1.00] (1.00-1.00) | 10/10 |
| 3 | 50 | 100,000 | 1.00 [1.00, 1.00] (1.00-1.00) | 1.00 [1.00, 1.00] (1.00-1.00) | 10/10 |
| 3 | 1000 | 1,000 | 0.00 [0.00, 0.00] (0.00-0.00) | 0.00 [0.00, 0.00] (0.00-0.00) | 0/10 |
| 3 | 1000 | 3,000 | 0.15 [0.07, 0.24] (0.00-0.42) | 0.00 [0.00, 0.00] (0.00-0.00) | 0/10 |
| 3 | 1000 | 10,000 | 0.52 [0.39, 0.64] (0.17-0.83) | 0.08 [0.03, 0.13] (0.00-0.25) | 0/10 |
| 3 | 1000 | 30,000 | 0.95 [0.87, 1.00] (0.58-1.00) | 0.77 [0.65, 0.88] (0.42-1.00) | 7/10 |
| 3 | 1000 | 100,000 | 1.00 [1.00, 1.00] (1.00-1.00) | 1.00 [1.00, 1.00] (1.00-1.00) | 10/10 |

## Table 2. Source (a), failure on: steps to first conflict

| passengers | cap | trajectories in 100,000 steps | first conflict in a V* cell, any | first with support two | steps to recall 0.8 (two) | steps to recall 1 (two) | conflicting cells outside V* (all seeds) |
|---|---|---|---|---|---|---|---|
| 2 | 50 | 2000 [2000, 2000] (2000-2000) | 759 [489, 1037] (134-1418); reached in 10/10 | 1940 [1407, 2521] (869-3576); reached in 10/10 | 14361 [13236, 15344] (11007-16670); reached in 10/10 | 25092 [21104, 29427] (16662-37181); reached in 10/10 | 0 |
| 2 | 1000 | 101 [101, 102] (101-102) | 2830 [2057, 3641] (1074-5113); reached in 10/10 | 11014 [9301, 12939] (7019-17512); reached in 10/10 | 46195 [39965, 52501] (30096-64176); reached in 10/10 | 67072 [57048, 77754] (39359-97298); reached in 10/10 | 0 |
| 3 | 50 | 2000 [2000, 2000] (2000-2000) | 1037 [726, 1380] (421-2005); reached in 10/10 | 2908 [2443, 3447] (1620-4643); reached in 10/10 | 11161 [8852, 13785] (6558-19681); reached in 10/10 | 12536 [10445, 14734] (8442-19681); reached in 10/10 | 0 |
| 3 | 1000 | 100 [100, 101] (100-101) | 2916 [1867, 4165] (1019-7291); reached in 10/10 | 9715 [7203, 12549] (4807-18489); reached in 10/10 | 31239 [23300, 40883] (14318-64683); reached in 10/10 | 41411 [33705, 51236] (27223-78467); reached in 10/10 | 0 |

## Table 3. Source (b), failure on: recall(n) of H over the training run

n counts every environment step of training. V* = 12 cells.

| passengers | n | recall, any | recall, two | seeds >= 0.8 (any) | seeds >= 0.8 (two) |
|---|---|---|---|---|---|
| 2 | 10,000 | 0.19 [0.15, 0.24] (0.08-0.33) | 0.01 [0.00, 0.03] (0.00-0.08) | 0/10 | 0/10 |
| 2 | 30,000 | 0.57 [0.53, 0.60] (0.50-0.67) | 0.19 [0.15, 0.24] (0.08-0.33) | 0/10 | 0/10 |
| 2 | 100,000 | 0.85 [0.81, 0.88] (0.75-0.92) | 0.53 [0.48, 0.57] (0.42-0.67) | 8/10 | 0/10 |
| 2 | 333,333 | 0.85 [0.81, 0.88] (0.75-0.92) | 0.54 [0.50, 0.58] (0.42-0.67) | 8/10 | 0/10 |
| 2 | 666,666 | 0.85 [0.81, 0.88] (0.75-0.92) | 0.55 [0.51, 0.59] (0.42-0.67) | 8/10 | 0/10 |
| 2 | 1,000,000 | 0.85 [0.81, 0.88] (0.75-0.92) | 0.55 [0.51, 0.59] (0.42-0.67) | 8/10 | 0/10 |
| 3 | 10,000 | 0.29 [0.20, 0.38] (0.00-0.50) | 0.01 [0.00, 0.03] (0.00-0.08) | 0/10 | 0/10 |
| 3 | 30,000 | 0.84 [0.80, 0.88] (0.75-0.92) | 0.38 [0.31, 0.44] (0.17-0.50) | 7/10 | 0/10 |
| 3 | 100,000 | 1.00 [1.00, 1.00] (1.00-1.00) | 1.00 [1.00, 1.00] (1.00-1.00) | 10/10 | 10/10 |
| 3 | 333,333 | 1.00 [1.00, 1.00] (1.00-1.00) | 1.00 [1.00, 1.00] (1.00-1.00) | 10/10 | 10/10 |
| 3 | 666,666 | 1.00 [1.00, 1.00] (1.00-1.00) | 1.00 [1.00, 1.00] (1.00-1.00) | 10/10 | 10/10 |
| 3 | 1,000,000 | 1.00 [1.00, 1.00] (1.00-1.00) | 1.00 [1.00, 1.00] (1.00-1.00) | 10/10 | 10/10 |

## Table 4. Source (b), failure on: first conflict

| passengers | in-scope rows of `pickup` | episodes | first conflict in a V* cell, any | first with support two | steps to recall 0.8 (two) | conflicting cells outside V* (all seeds) |
|---|---|---|---|---|---|---|
| 2 | 416514 [415813, 417358] (415064-419561) | 20944 [20912, 20976] (20853-21024) | 5921 [4813, 7007] (2427-8399); reached in 10/10 | 18124 [14407, 21586] (7518-26395); reached in 10/10 | reached in 0/10 | 0 |
| 3 | 412246 [411417, 412970] (409915-413624) | 13444 [13422, 13465] (13373-13501) | 5147 [3068, 7373] (878-12120); reached in 10/10 | 16183 [12889, 19081] (6316-21468); reached in 10/10 | 48248 [43946, 53154] (40068-64621); reached in 10/10 | 0 |

## Table 5. Source (b), failure on: each third of training alone

| passengers | third | in-scope rows | recall from this third, any | recall from this third, two | rows in V* cells per seed | rows in V* cells, all seeds |
|---|---|---|---|---|---|---|
| 2 | third 1 | 141544 [140896, 142349] (140184-144479) | 0.85 [0.81, 0.89] (0.75-0.92) | 0.54 [0.50, 0.58] (0.42-0.67) | 487.6 [470.2, 505.0] (450.0-529.0) | 4876 |
| 2 | third 2 | 137528 [137372, 137688] (137090-137932) | 0.01 [0.00, 0.03] (0.00-0.08) | 0.00 [0.00, 0.00] (0.00-0.00) | 8.9 [6.8, 11.4] (4.0-17.0) | 89 |
| 2 | third 3 | 137441 [137259, 137634] (137045-137983) | 0.00 [0.00, 0.00] (0.00-0.00) | 0.00 [0.00, 0.00] (0.00-0.00) | 7.8 [5.9, 9.7] (2.0-13.0) | 78 |
| 3 | third 1 | 138026 [137262, 138704] (135987-139399) | 1.00 [1.00, 1.00] (1.00-1.00) | 1.00 [1.00, 1.00] (1.00-1.00) | 589.8 [578.3, 599.5] (547.0-615.0) | 5898 |
| 3 | third 2 | 137276 [137089, 137468] (136868-137684) | 0.11 [0.05, 0.17] (0.00-0.25) | 0.00 [0.00, 0.00] (0.00-0.00) | 12.8 [11.2, 14.2] (7.0-16.0) | 128 |
| 3 | third 3 | 136945 [136757, 137133] (136376-137535) | 0.13 [0.06, 0.23] (0.00-0.50) | 0.01 [0.00, 0.03] (0.00-0.08) | 12.8 [9.9, 15.7] (5.0-21.0) | 128 |

## Table 6. Negative controls: cells with two outcomes and blames

A check is one (run, failure setting, prefix or third). Cells are counted once per run and failure setting.

| control | source | checks | cells with two outcomes | exact blames on own targets | unexplained profiles on own targets | loop additions on own targets | blames that include dest(P) | the blames, by target and column (checks) |
|---|---|---|---|---|---|---|---|---|
| P3, negative control N, in-scope rows | a | 400 | 0 | 412 | 0 | 0 | 4 | `next:at(P,Location)` blames `at(taxi,Location) & dest(P,Location)`: 4; `next:at(P,Location)` blames `at(taxi,Location) & others:count`: 8; `next:at(P,Location)` blames `at(taxi,Location) & others:required & others:count`: 4; `next:at(P,Location)` blames `at(taxi,Location)`: 396 |
| P3, negative control N, in-scope rows | b | 160 | 0 | 160 | 0 | 0 | 0 | `next:at(P,Location)` blames `at(taxi,Location)`: 160 |
| P5, H with failure off, in-scope rows | a | 200 | 0 | 206 | 0 | 0 | 2 | `next:at(P,Location)` blames `at(taxi,Location) & dest(P,Location)`: 2; `next:at(P,Location)` blames `at(taxi,Location) & others:count`: 4; `next:at(P,Location)` blames `at(taxi,Location) & others:required & others:count`: 2; `next:at(P,Location)` blames `at(taxi,Location)`: 198 |
| P5, H with failure off, in-scope rows | b | 80 | 0 | 80 | 0 | 0 | 0 | `next:at(P,Location)` blames `at(taxi,Location)`: 80 |
| N-out, failure off, table of all rows (source (b)) | b | 80 | 65 | 252 | 0 | 0 | 50 | `done` blames `dest(P,Location) & delivered(P) & others:on_agent_cell`: 2; `done` blames `dest(P,Location) & delivered(P)`: 23; `next:at(P,Location)` blames `at(taxi,Location)`: 80; `next:at(P,Location)` blames `others:in_taxi`: 61; `next:in(P,taxi)` blames `others:in_taxi`: 61; `reward` blames `dest(P,Location) & delivered(P) & others:on_agent_cell`: 2; `reward` blames `dest(P,Location) & delivered(P)`: 23 |

## Table 7. P4: `dest(P,Location)` under H (in-scope rows, n >= 1,000)

| source | failure | checks | blamed alone, support >= 2 | blamed alone, seen once or less | in a joint blame | added by the loop | coverage for reward at the largest n | runs with coverage > 0 |
|---|---|---|---|---|---|---|---|---|
| a | on | 200 | 0 | 0 | 190 | 0 | 1318 [1317, 1319] (1306-1320) | 40/40 |
| a | off | 200 | 0 | 0 | 2 | 0 | 1318 [1317, 1319] (1306-1320) | 40/40 |
| b | on | 80 | 0 | 0 | 52 | 0 | 1285 [1281, 1289] (1271-1304) | 20/20 |
| b | off | 80 | 0 | 0 | 0 | 0 | 1233 [1222, 1243] (1173-1265) | 20/20 |

## Table 8. Positive control (`at(P,Location)` masked), source (a), failure on

Found = one of its 4 true violating cells has two outcomes with support two. Blamed = the per-target check blames `at(P,Location)` alone with support of at least two on an own target, at that prefix.

| passengers | cap | n | seeds with a true cell found, any support | found, support two | `at(P,Location)` blamed alone, support two |
|---|---|---|---|---|---|
| 2 | 50 | 1,000 | 10/10 | 2/10 | 0/10 |
| 2 | 50 | 3,000 | 10/10 | 10/10 | 9/10 |
| 2 | 50 | 10,000 | 10/10 | 10/10 | 10/10 |
| 2 | 50 | 30,000 | 10/10 | 10/10 | 10/10 |
| 2 | 50 | 100,000 | 10/10 | 10/10 | 10/10 |
| 2 | 1000 | 1,000 | 9/10 | 0/10 | 0/10 |
| 2 | 1000 | 3,000 | 10/10 | 0/10 | 0/10 |
| 2 | 1000 | 10,000 | 10/10 | 10/10 | 10/10 |
| 2 | 1000 | 30,000 | 10/10 | 10/10 | 10/10 |
| 2 | 1000 | 100,000 | 10/10 | 10/10 | 10/10 |
| 3 | 50 | 1,000 | 10/10 | 1/10 | 1/10 |
| 3 | 50 | 3,000 | 10/10 | 10/10 | 8/10 |
| 3 | 50 | 10,000 | 10/10 | 10/10 | 10/10 |
| 3 | 50 | 30,000 | 10/10 | 10/10 | 10/10 |
| 3 | 50 | 100,000 | 10/10 | 10/10 | 10/10 |
| 3 | 1000 | 1,000 | 10/10 | 0/10 | 0/10 |
| 3 | 1000 | 3,000 | 10/10 | 0/10 | 0/10 |
| 3 | 1000 | 10,000 | 10/10 | 10/10 | 5/10 |
| 3 | 1000 | 30,000 | 10/10 | 10/10 | 10/10 |
| 3 | 1000 | 100,000 | 10/10 | 10/10 | 10/10 |

## Table 9. Source (b), failure off, table of all rows: the 4 cells of V*-all (no threshold)

| passengers | part of training | cells of the 4 found, any support | found, support two | seeds with all 4 (two) | conflicting cells outside V*-all (all seeds) | rows outside the scope |
|---|---|---|---|---|---|---|
| 2 | whole | 4.00 [4.00, 4.00] (4.00-4.00) | 3.90 [3.70, 4.00] (3.00-4.00) | 9/10 | 0 | 13885 [12261, 15519] (9908-17764) |
| 2 | third 1 | 4.00 [4.00, 4.00] (4.00-4.00) | 3.90 [3.70, 4.00] (3.00-4.00) | 9/10 | 0 |  |
| 2 | third 2 | 0.20 [0.00, 0.50] (0.00-1.00) | 0.00 [0.00, 0.00] (0.00-0.00) | 0/10 | 0 |  |
| 2 | third 3 | 0.10 [0.00, 0.30] (0.00-1.00) | 0.00 [0.00, 0.00] (0.00-0.00) | 0/10 | 0 |  |
| 3 | whole | 4.00 [4.00, 4.00] (4.00-4.00) | 4.00 [4.00, 4.00] (4.00-4.00) | 10/10 | 7 | 82006 [77592, 85980] (70746-90181) |
| 3 | third 1 | 4.00 [4.00, 4.00] (4.00-4.00) | 4.00 [4.00, 4.00] (4.00-4.00) | 10/10 | 7 |  |
| 3 | third 2 | 3.10 [2.50, 3.60] (1.00-4.00) | 1.80 [1.30, 2.40] (1.00-3.00) | 0/10 | 0 |  |
| 3 | third 3 | 1.20 [0.70, 1.80] (0.00-3.00) | 0.60 [0.20, 1.10] (0.00-2.00) | 0/10 | 0 |  |

### The per-target check of H on the table of all rows (whole run)

| passengers | target | rule that fired (runs) | columns added by the loop (runs) | first round: column, primary test, thinned test (runs) | exact blames (runs) |
|---|---|---|---|---|---|
| 2 | `reward` | independence test: 10 | others:required, dest(P,Location): 10 | dest(P,Location) rejects (thinned: borderline): 1; dest(P,Location) rejects (thinned: does not reject): 9; others:count rejects (thinned: rejects): 10; others:required rejects (thinned: rejects): 10 | none |
| 2 | `done` | independence test: 10 | others:required, dest(P,Location): 10 | dest(P,Location) rejects (thinned: borderline): 1; dest(P,Location) rejects (thinned: does not reject): 9; others:count rejects (thinned: rejects): 10; others:required rejects (thinned: rejects): 10 | none |
| 2 | `next:at(P,Location)` | independence test: 10 | at(taxi,Location), others:required, dest(P,Location): 10 | at(taxi,Location) rejects (thinned: rejects): 10; dest(P,Location) rejects (thinned: borderline): 1; dest(P,Location) rejects (thinned: does not reject): 9; others:count rejects (thinned: borderline): 6; others:count rejects (thinned: does not reject): 2; others:count rejects (thinned: rejects): 2; others:on_agent_cell rejects (thinned: borderline): 9; others:on_agent_cell rejects (thinned: n/a): 1; others:required rejects (thinned: borderline): 6; others:required rejects (thinned: does not reject): 2; others:required rejects (thinned: rejects): 2 | none |
| 2 | `next:at(taxi,Location)` | exact conflict rule: 10 | n/a | n/a | none |
| 2 | `next:in(P,taxi)` | independence test: 10 | others:required, dest(P,Location): 10 | dest(P,Location) rejects (thinned: borderline): 1; dest(P,Location) rejects (thinned: does not reject): 9; others:count rejects (thinned: rejects): 10; others:required rejects (thinned: rejects): 10 | none |
| 3 | `reward` | independence test: 10 | others:count, dest(P,Location): 10 | delivered(P) rejects (thinned: rejects): 10; dest(P,Location) rejects (thinned: rejects): 10; others:count rejects (thinned: rejects): 10; others:on_agent_cell does not reject (thinned: n/a): 2; others:required rejects (thinned: rejects): 10 | none |
| 3 | `done` | independence test: 10 | others:count, dest(P,Location): 10 | delivered(P) rejects (thinned: borderline): 1; delivered(P) rejects (thinned: rejects): 9; dest(P,Location) rejects (thinned: rejects): 10; others:count rejects (thinned: rejects): 10; others:on_agent_cell does not reject (thinned: borderline): 1; others:on_agent_cell does not reject (thinned: does not reject): 3; others:required rejects (thinned: rejects): 10 | none |
| 3 | `next:at(P,Location)` | independence test: 10 | at(taxi,Location), others:count, dest(P,Location): 10 | at(taxi,Location) rejects (thinned: rejects): 10; delivered(P) rejects (thinned: borderline): 1; delivered(P) rejects (thinned: does not reject): 1; delivered(P) rejects (thinned: rejects): 8; dest(P,Location) rejects (thinned: borderline): 1; dest(P,Location) rejects (thinned: does not reject): 1; dest(P,Location) rejects (thinned: rejects): 8; others:count rejects (thinned: rejects): 10; others:on_agent_cell rejects (thinned: rejects): 10; others:required rejects (thinned: borderline): 4; others:required rejects (thinned: does not reject): 6 | none |
| 3 | `next:at(taxi,Location)` | exact conflict rule: 10 | n/a | n/a | none |
| 3 | `next:in(P,taxi)` | independence test: 10 | others:count, dest(P,Location): 10 | delivered(P) rejects (thinned: borderline): 1; delivered(P) rejects (thinned: rejects): 9; dest(P,Location) rejects (thinned: borderline): 1; dest(P,Location) rejects (thinned: rejects): 9; others:count rejects (thinned: rejects): 10; others:on_agent_cell does not reject (thinned: n/a): 2; others:required rejects (thinned: rejects): 10 | none |

## Table 10. Per-target check: every blame, the rule that fired and its support

In-scope rows, at the largest n (source (a): n = 100,000; source (b): the whole run). `runs` = seeds with that blame. The next value of a kept summary column is not certified.

| source and setting | candidate | target | rule | kind | columns | runs | support: min-median-max | acted on / seen once / no pair (runs) |
|---|---|---|---|---|---|---|---|---|
| a, 2 passengers, cap 50, failure on | H | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 213-228-246 | 10 / 0 / 0 |
| a, 2 passengers, cap 50, failure on | H | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 239-250-265 | 10 / 0 / 0 |
| a, 2 passengers, cap 50, failure on | H | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 213-228-246 | 10 / 0 / 0 |
| a, 2 passengers, cap 50, failure on | H-json | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 213-228-246 | 10 / 0 / 0 |
| a, 2 passengers, cap 50, failure on | H-json | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 213-228-246 | 10 / 0 / 0 |
| a, 2 passengers, cap 50, failure on | N | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 239-250-265 | 10 / 0 / 0 |
| a, 2 passengers, cap 50, failure on | positive | `done` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 201-218-234 | 10 / 0 / 0 |
| a, 2 passengers, cap 50, failure on | positive | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 210-226-241 | 10 / 0 / 0 |
| a, 2 passengers, cap 50, failure on | positive | `next:in(P,taxi)` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 201-218-234 | 10 / 0 / 0 |
| a, 2 passengers, cap 50, failure on | positive | `reward` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 201-218-234 | 10 / 0 / 0 |
| a, 2 passengers, cap 50, failure on | positive | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 210-226-241 | 10 / 0 / 0 |
| a, 2 passengers, cap 50, failure off | H | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 239-250-265 | 10 / 0 / 0 |
| a, 2 passengers, cap 50, failure off | N | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 239-250-265 | 10 / 0 / 0 |
| a, 2 passengers, cap 50, failure off | positive | `done` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 201-218-234 | 10 / 0 / 0 |
| a, 2 passengers, cap 50, failure off | positive | `next:in(P,taxi)` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 201-218-234 | 10 / 0 / 0 |
| a, 2 passengers, cap 50, failure off | positive | `reward` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 201-218-234 | 10 / 0 / 0 |
| a, 2 passengers, cap 1000, failure on | H | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 28-36-40 | 10 / 0 / 0 |
| a, 2 passengers, cap 1000, failure on | H | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 48-50-50 | 10 / 0 / 0 |
| a, 2 passengers, cap 1000, failure on | H | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 28-36-40 | 10 / 0 / 0 |
| a, 2 passengers, cap 1000, failure on | H-json | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 28-36-40 | 10 / 0 / 0 |
| a, 2 passengers, cap 1000, failure on | H-json | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 28-36-40 | 10 / 0 / 0 |
| a, 2 passengers, cap 1000, failure on | N | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 48-50-50 | 10 / 0 / 0 |
| a, 2 passengers, cap 1000, failure on | positive | `done` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 33-40-44 | 10 / 0 / 0 |
| a, 2 passengers, cap 1000, failure on | positive | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 29-34-41 | 10 / 0 / 0 |
| a, 2 passengers, cap 1000, failure on | positive | `next:in(P,taxi)` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 33-40-44 | 10 / 0 / 0 |
| a, 2 passengers, cap 1000, failure on | positive | `reward` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 33-40-44 | 10 / 0 / 0 |
| a, 2 passengers, cap 1000, failure on | positive | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 29-34-41 | 10 / 0 / 0 |
| a, 2 passengers, cap 1000, failure off | H | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 48-50-50 | 10 / 0 / 0 |
| a, 2 passengers, cap 1000, failure off | N | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 48-50-50 | 10 / 0 / 0 |
| a, 2 passengers, cap 1000, failure off | positive | `done` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 33-40-44 | 10 / 0 / 0 |
| a, 2 passengers, cap 1000, failure off | positive | `next:in(P,taxi)` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 33-40-44 | 10 / 0 / 0 |
| a, 2 passengers, cap 1000, failure off | positive | `reward` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 33-40-44 | 10 / 0 / 0 |
| b, 2 passengers, failure on | H | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 8-12-16 | 10 / 0 / 0 |
| b, 2 passengers, failure on | H | `done` | exact conflict rule | jointly blamed | `dest(P,Location) & others:on_agent_cell` | 7/10 | 1-2-4 | 6 / 1 / 0 |
| b, 2 passengers, failure on | H | `done` | exact conflict rule | jointly blamed | `others:required & others:on_agent_cell & others:count` | 3/10 | 1-1-1 | 0 / 3 / 0 |
| b, 2 passengers, failure on | H | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 1049-1080-1106 | 10 / 0 / 0 |
| b, 2 passengers, failure on | H | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 8-12-16 | 10 / 0 / 0 |
| b, 2 passengers, failure on | H | `reward` | exact conflict rule | jointly blamed | `dest(P,Location) & others:on_agent_cell` | 7/10 | 1-2-4 | 6 / 1 / 0 |
| b, 2 passengers, failure on | H | `reward` | exact conflict rule | jointly blamed | `others:required & others:on_agent_cell & others:count` | 3/10 | 1-1-1 | 0 / 3 / 0 |
| b, 2 passengers, failure on | H-json | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 8-12-16 | 10 / 0 / 0 |
| b, 2 passengers, failure on | H-json | `done` | exact conflict rule | jointly blamed | `dest(P,Location) & others:on_agent_cell` | 7/10 | 1-2-4 | 6 / 1 / 0 |
| b, 2 passengers, failure on | H-json | `done` | exact conflict rule | jointly blamed | `others:required & others:on_agent_cell & others:count` | 3/10 | 1-1-1 | 0 / 3 / 0 |
| b, 2 passengers, failure on | H-json | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 8-12-16 | 10 / 0 / 0 |
| b, 2 passengers, failure on | H-json | `reward` | exact conflict rule | jointly blamed | `dest(P,Location) & others:on_agent_cell` | 7/10 | 1-2-4 | 6 / 1 / 0 |
| b, 2 passengers, failure on | H-json | `reward` | exact conflict rule | jointly blamed | `others:required & others:on_agent_cell & others:count` | 3/10 | 1-1-1 | 0 / 3 / 0 |
| b, 2 passengers, failure on | N | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 1049-1080-1106 | 10 / 0 / 0 |
| b, 2 passengers, failure on | positive | `done` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 131-143-153 | 10 / 0 / 0 |
| b, 2 passengers, failure on | positive | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 8-12-16 | 10 / 0 / 0 |
| b, 2 passengers, failure on | positive | `next:in(P,taxi)` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 131-143-153 | 10 / 0 / 0 |
| b, 2 passengers, failure on | positive | `reward` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 131-143-153 | 10 / 0 / 0 |
| b, 2 passengers, failure on | positive | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 8-12-16 | 10 / 0 / 0 |
| b, 2 passengers, failure off | H | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 1054-1078-1092 | 10 / 0 / 0 |
| b, 2 passengers, failure off | N | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 1054-1078-1092 | 10 / 0 / 0 |
| b, 2 passengers, failure off | positive | `done` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 131-144-150 | 10 / 0 / 0 |
| b, 2 passengers, failure off | positive | `next:in(P,taxi)` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 131-144-150 | 10 / 0 / 0 |
| b, 2 passengers, failure off | positive | `reward` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 131-144-150 | 10 / 0 / 0 |
| a, 3 passengers, cap 50, failure on | H | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 108-128-153 | 10 / 0 / 0 |
| a, 3 passengers, cap 50, failure on | H | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 322-366-376 | 10 / 0 / 0 |
| a, 3 passengers, cap 50, failure on | H | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 108-128-153 | 10 / 0 / 0 |
| a, 3 passengers, cap 50, failure on | H-json | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 108-128-153 | 10 / 0 / 0 |
| a, 3 passengers, cap 50, failure on | H-json | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 108-128-153 | 10 / 0 / 0 |
| a, 3 passengers, cap 50, failure on | N | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 322-366-376 | 10 / 0 / 0 |
| a, 3 passengers, cap 50, failure on | positive | `done` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 105-125-148 | 10 / 0 / 0 |
| a, 3 passengers, cap 50, failure on | positive | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 108-128-153 | 10 / 0 / 0 |
| a, 3 passengers, cap 50, failure on | positive | `next:in(P,taxi)` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 105-125-148 | 10 / 0 / 0 |
| a, 3 passengers, cap 50, failure on | positive | `reward` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 105-125-148 | 10 / 0 / 0 |
| a, 3 passengers, cap 50, failure on | positive | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 108-128-153 | 10 / 0 / 0 |
| a, 3 passengers, cap 50, failure off | H | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 322-366-376 | 10 / 0 / 0 |
| a, 3 passengers, cap 50, failure off | N | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 322-366-376 | 10 / 0 / 0 |
| a, 3 passengers, cap 50, failure off | positive | `done` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 105-125-148 | 10 / 0 / 0 |
| a, 3 passengers, cap 50, failure off | positive | `next:in(P,taxi)` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 105-125-148 | 10 / 0 / 0 |
| a, 3 passengers, cap 50, failure off | positive | `reward` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 105-125-148 | 10 / 0 / 0 |
| a, 3 passengers, cap 1000, failure on | H | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 21-29-31 | 10 / 0 / 0 |
| a, 3 passengers, cap 1000, failure on | H | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 49-49-50 | 10 / 0 / 0 |
| a, 3 passengers, cap 1000, failure on | H | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 21-29-31 | 10 / 0 / 0 |
| a, 3 passengers, cap 1000, failure on | H-json | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 21-29-31 | 10 / 0 / 0 |
| a, 3 passengers, cap 1000, failure on | H-json | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 21-29-31 | 10 / 0 / 0 |
| a, 3 passengers, cap 1000, failure on | N | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 49-49-50 | 10 / 0 / 0 |
| a, 3 passengers, cap 1000, failure on | positive | `done` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 24-29-33 | 10 / 0 / 0 |
| a, 3 passengers, cap 1000, failure on | positive | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 23-28-30 | 10 / 0 / 0 |
| a, 3 passengers, cap 1000, failure on | positive | `next:in(P,taxi)` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 24-29-33 | 10 / 0 / 0 |
| a, 3 passengers, cap 1000, failure on | positive | `reward` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 24-29-33 | 10 / 0 / 0 |
| a, 3 passengers, cap 1000, failure on | positive | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 23-28-30 | 10 / 0 / 0 |
| a, 3 passengers, cap 1000, failure off | H | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 49-49-50 | 10 / 0 / 0 |
| a, 3 passengers, cap 1000, failure off | N | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 49-49-50 | 10 / 0 / 0 |
| a, 3 passengers, cap 1000, failure off | positive | `done` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 24-29-33 | 10 / 0 / 0 |
| a, 3 passengers, cap 1000, failure off | positive | `next:in(P,taxi)` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 24-29-33 | 10 / 0 / 0 |
| a, 3 passengers, cap 1000, failure off | positive | `reward` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 24-29-33 | 10 / 0 / 0 |
| b, 3 passengers, failure on | H | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 59-68-71 | 10 / 0 / 0 |
| b, 3 passengers, failure on | H | `done` | exact conflict rule | jointly blamed | `others:on_agent_cell & others:count` | 1/10 | 1-1-1 | 0 / 1 / 0 |
| b, 3 passengers, failure on | H | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 1074-1100-1132 | 10 / 0 / 0 |
| b, 3 passengers, failure on | H | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 59-68-71 | 10 / 0 / 0 |
| b, 3 passengers, failure on | H | `reward` | exact conflict rule | jointly blamed | `others:on_agent_cell & others:count` | 1/10 | 1-1-1 | 0 / 1 / 0 |
| b, 3 passengers, failure on | H-json | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 59-68-71 | 10 / 0 / 0 |
| b, 3 passengers, failure on | H-json | `done` | exact conflict rule | jointly blamed | `others:on_agent_cell & others:count` | 1/10 | 1-1-1 | 0 / 1 / 0 |
| b, 3 passengers, failure on | H-json | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 59-68-71 | 10 / 0 / 0 |
| b, 3 passengers, failure on | H-json | `reward` | exact conflict rule | jointly blamed | `others:on_agent_cell & others:count` | 1/10 | 1-1-1 | 0 / 1 / 0 |
| b, 3 passengers, failure on | N | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 1074-1100-1132 | 10 / 0 / 0 |
| b, 3 passengers, failure on | positive | `done` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 156-164-173 | 10 / 0 / 0 |
| b, 3 passengers, failure on | positive | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 58-66-71 | 10 / 0 / 0 |
| b, 3 passengers, failure on | positive | `next:in(P,taxi)` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 156-164-173 | 10 / 0 / 0 |
| b, 3 passengers, failure on | positive | `reward` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 156-164-173 | 10 / 0 / 0 |
| b, 3 passengers, failure on | positive | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 58-66-71 | 10 / 0 / 0 |
| b, 3 passengers, failure off | H | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 1093-1186-1256 | 10 / 0 / 0 |
| b, 3 passengers, failure off | N | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 1093-1186-1256 | 10 / 0 / 0 |
| b, 3 passengers, failure off | positive | `done` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 121-147-192 | 10 / 0 / 0 |
| b, 3 passengers, failure off | positive | `next:in(P,taxi)` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 121-147-192 | 10 / 0 / 0 |
| b, 3 passengers, failure off | positive | `reward` | exact conflict rule | blamed | `at(P,Location)` | 10/10 | 121-147-192 | 10 / 0 / 0 |

## Table 11. Coverage per masked column for reward, and status, at the largest n

| source and setting | candidate | masked column | coverage for reward | status (runs) |
|---|---|---|---|---|
| a, 2 passengers, cap 50, failure on | H | `dest(P,Location)` | 1320 [1320, 1320] (1320-1320) | no conflict found: 10 |
| a, 2 passengers, cap 50, failure on | H | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| a, 2 passengers, cap 50, failure on | H | `others:required` | 0 [0, 0] (0-0) | no conflict found: 1; untested: 9 |
| a, 2 passengers, cap 50, failure on | H | `others:on_agent_cell` | 72 [72, 72] (71-72) | blamed: 10 |
| a, 2 passengers, cap 50, failure on | H | `others:count` | 0 [0, 0] (0-0) | no conflict found: 1; untested: 9 |
| a, 2 passengers, cap 50, failure on | N | `dest(P,Location)` | 1377 [1374, 1379] (1369-1382) | no conflict found: 10 |
| a, 2 passengers, cap 50, failure on | N | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| a, 2 passengers, cap 50, failure on | N | `others:required` | 0 [0, 0] (0-0) | no conflict found: 1; untested: 9 |
| a, 2 passengers, cap 50, failure on | N | `others:count` | 0 [0, 0] (0-0) | no conflict found: 1; untested: 9 |
| a, 2 passengers, cap 50, failure off | H | `dest(P,Location)` | 1320 [1320, 1320] (1320-1320) | no conflict found: 10 |
| a, 2 passengers, cap 50, failure off | H | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| a, 2 passengers, cap 50, failure off | H | `others:required` | 0 [0, 0] (0-0) | no conflict found: 1; untested: 9 |
| a, 2 passengers, cap 50, failure off | H | `others:on_agent_cell` | 72 [72, 72] (71-72) | no conflict found: 10 |
| a, 2 passengers, cap 50, failure off | H | `others:count` | 0 [0, 0] (0-0) | no conflict found: 1; untested: 9 |
| a, 2 passengers, cap 50, failure off | N | `dest(P,Location)` | 1377 [1374, 1379] (1369-1382) | no conflict found: 10 |
| a, 2 passengers, cap 50, failure off | N | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| a, 2 passengers, cap 50, failure off | N | `others:required` | 0 [0, 0] (0-0) | no conflict found: 1; untested: 9 |
| a, 2 passengers, cap 50, failure off | N | `others:count` | 0 [0, 0] (0-0) | no conflict found: 1; untested: 9 |
| a, 2 passengers, cap 1000, failure on | H | `dest(P,Location)` | 1314 [1311, 1317] (1306-1320) | no conflict found: 10 |
| a, 2 passengers, cap 1000, failure on | H | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| a, 2 passengers, cap 1000, failure on | H | `others:required` | 873 [791, 954] (704-1084) | no conflict found: 10 |
| a, 2 passengers, cap 1000, failure on | H | `others:on_agent_cell` | 51 [47, 54] (41-58) | blamed: 10 |
| a, 2 passengers, cap 1000, failure on | H | `others:count` | 873 [795, 956] (704-1084) | no conflict found: 10 |
| a, 2 passengers, cap 1000, failure on | N | `dest(P,Location)` | 1318 [1314, 1320] (1306-1324) | no conflict found: 10 |
| a, 2 passengers, cap 1000, failure on | N | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| a, 2 passengers, cap 1000, failure on | N | `others:required` | 873 [794, 954] (704-1083) | no conflict found: 10 |
| a, 2 passengers, cap 1000, failure on | N | `others:count` | 873 [792, 954] (704-1083) | no conflict found: 10 |
| a, 2 passengers, cap 1000, failure off | H | `dest(P,Location)` | 1314 [1311, 1317] (1306-1320) | no conflict found: 10 |
| a, 2 passengers, cap 1000, failure off | H | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| a, 2 passengers, cap 1000, failure off | H | `others:required` | 873 [793, 952] (704-1084) | no conflict found: 10 |
| a, 2 passengers, cap 1000, failure off | H | `others:on_agent_cell` | 51 [47, 54] (41-58) | no conflict found: 10 |
| a, 2 passengers, cap 1000, failure off | H | `others:count` | 873 [792, 955] (704-1084) | no conflict found: 10 |
| a, 2 passengers, cap 1000, failure off | N | `dest(P,Location)` | 1318 [1314, 1321] (1306-1324) | no conflict found: 10 |
| a, 2 passengers, cap 1000, failure off | N | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| a, 2 passengers, cap 1000, failure off | N | `others:required` | 873 [793, 951] (704-1083) | no conflict found: 10 |
| a, 2 passengers, cap 1000, failure off | N | `others:count` | 873 [792, 952] (704-1083) | no conflict found: 10 |
| b, 2 passengers, failure on | H | `dest(P,Location)` | 1284 [1278, 1291] (1271-1304) | no conflict found: 10 |
| b, 2 passengers, failure on | H | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| b, 2 passengers, failure on | H | `others:required` | 1251 [1241, 1260] (1225-1269) | no conflict found: 10 |
| b, 2 passengers, failure on | H | `others:on_agent_cell` | 16 [13, 18] (9-24) | blamed: 10 |
| b, 2 passengers, failure on | H | `others:count` | 1251 [1241, 1260] (1225-1269) | no conflict found: 10 |
| b, 2 passengers, failure on | N | `dest(P,Location)` | 1286 [1280, 1294] (1272-1306) | no conflict found: 10 |
| b, 2 passengers, failure on | N | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| b, 2 passengers, failure on | N | `others:required` | 1247 [1238, 1255] (1224-1264) | no conflict found: 10 |
| b, 2 passengers, failure on | N | `others:count` | 1247 [1238, 1255] (1224-1264) | no conflict found: 10 |
| b, 2 passengers, failure off | H | `dest(P,Location)` | 1248 [1240, 1256] (1227-1265) | no conflict found: 10 |
| b, 2 passengers, failure off | H | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| b, 2 passengers, failure off | H | `others:required` | 1203 [1189, 1217] (1156-1239) | no conflict found: 10 |
| b, 2 passengers, failure off | H | `others:on_agent_cell` | 9 [6, 11] (2-15) | no conflict found: 10 |
| b, 2 passengers, failure off | H | `others:count` | 1203 [1189, 1217] (1156-1239) | no conflict found: 10 |
| b, 2 passengers, failure off | N | `dest(P,Location)` | 1250 [1242, 1258] (1227-1266) | no conflict found: 10 |
| b, 2 passengers, failure off | N | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| b, 2 passengers, failure off | N | `others:required` | 1198 [1183, 1212] (1153-1235) | no conflict found: 10 |
| b, 2 passengers, failure off | N | `others:count` | 1198 [1183, 1211] (1153-1235) | no conflict found: 10 |
| a, 3 passengers, cap 50, failure on | H | `dest(P,Location)` | 1320 [1320, 1320] (1320-1320) | no conflict found: 10 |
| a, 3 passengers, cap 50, failure on | H | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| a, 3 passengers, cap 50, failure on | H | `others:required` | 0 [0, 0] (0-0) | untested: 10 |
| a, 3 passengers, cap 50, failure on | H | `others:on_agent_cell` | 72 [72, 72] (72-72) | blamed: 10 |
| a, 3 passengers, cap 50, failure on | H | `others:count` | 0 [0, 1] (0-2) | no conflict found: 2; untested: 8 |
| a, 3 passengers, cap 50, failure on | N | `dest(P,Location)` | 1392 [1392, 1392] (1392-1392) | no conflict found: 10 |
| a, 3 passengers, cap 50, failure on | N | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| a, 3 passengers, cap 50, failure on | N | `others:required` | 0 [0, 0] (0-0) | untested: 10 |
| a, 3 passengers, cap 50, failure on | N | `others:count` | 0 [0, 1] (0-2) | no conflict found: 2; untested: 8 |
| a, 3 passengers, cap 50, failure off | H | `dest(P,Location)` | 1320 [1320, 1320] (1320-1320) | no conflict found: 10 |
| a, 3 passengers, cap 50, failure off | H | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| a, 3 passengers, cap 50, failure off | H | `others:required` | 0 [0, 0] (0-0) | untested: 10 |
| a, 3 passengers, cap 50, failure off | H | `others:on_agent_cell` | 72 [72, 72] (72-72) | no conflict found: 10 |
| a, 3 passengers, cap 50, failure off | H | `others:count` | 0 [0, 1] (0-2) | no conflict found: 2; untested: 8 |
| a, 3 passengers, cap 50, failure off | N | `dest(P,Location)` | 1392 [1392, 1392] (1392-1392) | no conflict found: 10 |
| a, 3 passengers, cap 50, failure off | N | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| a, 3 passengers, cap 50, failure off | N | `others:required` | 0 [0, 0] (0-0) | untested: 10 |
| a, 3 passengers, cap 50, failure off | N | `others:count` | 0 [0, 1] (0-2) | no conflict found: 2; untested: 8 |
| a, 3 passengers, cap 1000, failure on | H | `dest(P,Location)` | 1318 [1316, 1319] (1314-1320) | no conflict found: 10 |
| a, 3 passengers, cap 1000, failure on | H | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| a, 3 passengers, cap 1000, failure on | H | `others:required` | 103 [62, 147] (8-250) | no conflict found: 10 |
| a, 3 passengers, cap 1000, failure on | H | `others:on_agent_cell` | 71 [70, 72] (68-72) | blamed: 10 |
| a, 3 passengers, cap 1000, failure on | H | `others:count` | 1070 [990, 1135] (772-1184) | no conflict found: 10 |
| a, 3 passengers, cap 1000, failure on | N | `dest(P,Location)` | 1357 [1353, 1362] (1349-1375) | no conflict found: 10 |
| a, 3 passengers, cap 1000, failure on | N | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| a, 3 passengers, cap 1000, failure on | N | `others:required` | 103 [61, 148] (8-250) | no conflict found: 10 |
| a, 3 passengers, cap 1000, failure on | N | `others:count` | 1077 [995, 1145] (776-1203) | no conflict found: 10 |
| a, 3 passengers, cap 1000, failure off | H | `dest(P,Location)` | 1318 [1316, 1319] (1314-1320) | no conflict found: 10 |
| a, 3 passengers, cap 1000, failure off | H | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| a, 3 passengers, cap 1000, failure off | H | `others:required` | 103 [62, 148] (8-250) | no conflict found: 10 |
| a, 3 passengers, cap 1000, failure off | H | `others:on_agent_cell` | 71 [70, 72] (68-72) | no conflict found: 10 |
| a, 3 passengers, cap 1000, failure off | H | `others:count` | 1070 [987, 1134] (772-1184) | no conflict found: 10 |
| a, 3 passengers, cap 1000, failure off | N | `dest(P,Location)` | 1357 [1353, 1362] (1349-1375) | no conflict found: 10 |
| a, 3 passengers, cap 1000, failure off | N | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| a, 3 passengers, cap 1000, failure off | N | `others:required` | 103 [63, 147] (8-250) | no conflict found: 10 |
| a, 3 passengers, cap 1000, failure off | N | `others:count` | 1077 [994, 1145] (776-1203) | no conflict found: 10 |
| b, 3 passengers, failure on | H | `dest(P,Location)` | 1286 [1282, 1290] (1277-1297) | no conflict found: 10 |
| b, 3 passengers, failure on | H | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| b, 3 passengers, failure on | H | `others:required` | 1218 [1203, 1235] (1184-1277) | no conflict found: 10 |
| b, 3 passengers, failure on | H | `others:on_agent_cell` | 71 [71, 72] (69-72) | blamed: 10 |
| b, 3 passengers, failure on | H | `others:count` | 1268 [1261, 1276] (1248-1290) | no conflict found: 10 |
| b, 3 passengers, failure on | N | `dest(P,Location)` | 1319 [1314, 1324] (1304-1332) | no conflict found: 10 |
| b, 3 passengers, failure on | N | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| b, 3 passengers, failure on | N | `others:required` | 1217 [1202, 1234] (1184-1277) | no conflict found: 10 |
| b, 3 passengers, failure on | N | `others:count` | 1292 [1285, 1298] (1274-1309) | no conflict found: 10 |
| b, 3 passengers, failure off | H | `dest(P,Location)` | 1217 [1203, 1231] (1173-1255) | no conflict found: 10 |
| b, 3 passengers, failure off | H | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| b, 3 passengers, failure off | H | `others:required` | 1066 [1040, 1090] (983-1129) | no conflict found: 10 |
| b, 3 passengers, failure off | H | `others:on_agent_cell` | 70 [68, 71] (66-72) | no conflict found: 10 |
| b, 3 passengers, failure off | H | `others:count` | 1177 [1151, 1201] (1106-1240) | no conflict found: 10 |
| b, 3 passengers, failure off | N | `dest(P,Location)` | 1242 [1226, 1257] (1194-1279) | no conflict found: 10 |
| b, 3 passengers, failure off | N | `delivered(P)` | 0 [0, 0] (0-0) | untested: 10 |
| b, 3 passengers, failure off | N | `others:required` | 1066 [1040, 1089] (983-1128) | no conflict found: 10 |
| b, 3 passengers, failure off | N | `others:count` | 1191 [1165, 1216] (1121-1254) | no conflict found: 10 |

## Table 12. Summary target of N: reported only, not certified

| source and setting | target | runs in which it is a function of its parents | share of groups with mixed outcomes | note |
|---|---|---|---|---|
| a, 2 passengers, cap 50, failure on | `next:others:on_agent_cell` | 0/10 | 0.015 [0.015, 0.015] (0.015-0.015) | not certified |
| a, 2 passengers, cap 50, failure off | `next:others:on_agent_cell` | 0/10 | 0.015 [0.015, 0.015] (0.015-0.015) | not certified |
| a, 2 passengers, cap 1000, failure on | `next:others:on_agent_cell` | 0/10 | 0.015 [0.015, 0.015] (0.015-0.015) | not certified |
| a, 2 passengers, cap 1000, failure off | `next:others:on_agent_cell` | 0/10 | 0.015 [0.015, 0.015] (0.015-0.015) | not certified |
| b, 2 passengers, failure on | `next:others:on_agent_cell` | 0/10 | 0.015 [0.014, 0.015] (0.013-0.015) | not certified |
| b, 2 passengers, failure off | `next:others:on_agent_cell` | 0/10 | 0.014 [0.014, 0.015] (0.013-0.015) | not certified |
| a, 3 passengers, cap 50, failure on | `next:others:on_agent_cell` | 0/10 | 0.015 [0.015, 0.015] (0.015-0.015) | not certified |
| a, 3 passengers, cap 50, failure off | `next:others:on_agent_cell` | 0/10 | 0.015 [0.015, 0.015] (0.015-0.015) | not certified |
| a, 3 passengers, cap 1000, failure on | `next:others:on_agent_cell` | 0/10 | 0.015 [0.015, 0.015] (0.015-0.015) | not certified |
| a, 3 passengers, cap 1000, failure off | `next:others:on_agent_cell` | 0/10 | 0.015 [0.015, 0.015] (0.015-0.015) | not certified |
| b, 3 passengers, failure on | `next:others:on_agent_cell` | 0/10 | 0.015 [0.015, 0.015] (0.015-0.015) | not certified |
| b, 3 passengers, failure off | `next:others:on_agent_cell` | 0/10 | 0.015 [0.015, 0.015] (0.015-0.015) | not certified |

## Table 13. H (`taxi.yaml`) against H-json (`pickup.json`)

Cells with two outcomes and their first steps differ in 0 of 560 checks (the constant column `in(P,taxi)` left out of the cell name).

| blame present under one candidate only | checks |
|---|---|
| next:at(P,Location): blamed at(taxi,Location) (H only) | 556 |
| next:at(P,Location): jointly blamed at(taxi,Location) & dest(P,Location) (H only) | 4 |
| next:at(P,Location): jointly blamed at(taxi,Location) & others:count (H only) | 8 |
| next:at(P,Location): jointly blamed at(taxi,Location) & others:required & others:count (H only) | 4 |

## Table 14. Logged conflicts and the simulator's counterexamples (failure on)

A logged conflict cell matches when a counterexample of the existing sampling verifier has the same abstract state and action. The blamed column is given on each side and need not be equal.

| passengers | simulator | nodes the simulator blames (counterexamples) | log | logged conflict cells | of them matching a counterexample cell | counterexample cells |
|---|---|---|---|---|---|---|
| 2 | 8 violations in 600 pairs; 7 stored; 6 distinct cells, 6 in V*; same cell on both sides in 7/7 | at(Q,Location): 5; at(Q,Location) & dest(Q,Location): 1; delivered(Q) & dest(Q,Location): 1 | a, cap 50, n = 100,000 | 12.00 [12.00, 12.00] (12.00-12.00) | 6.00 [6.00, 6.00] (6.00-6.00) | of 6 |
| 2 | 8 violations in 600 pairs; 7 stored; 6 distinct cells, 6 in V*; same cell on both sides in 7/7 | at(Q,Location): 5; at(Q,Location) & dest(Q,Location): 1; delivered(Q) & dest(Q,Location): 1 | a, cap 1000, n = 100,000 | 12.00 [12.00, 12.00] (12.00-12.00) | 6.00 [6.00, 6.00] (6.00-6.00) | of 6 |
| 2 | 8 violations in 600 pairs; 7 stored; 6 distinct cells, 6 in V*; same cell on both sides in 7/7 | at(Q,Location): 5; at(Q,Location) & dest(Q,Location): 1; delivered(Q) & dest(Q,Location): 1 | b, whole run | 10.20 [9.70, 10.60] (9.00-11.00) | 5.30 [4.90, 5.70] (4.00-6.00) | of 6 |
| 3 | 4 violations in 600 pairs; 4 stored; 4 distinct cells, 4 in V*; same cell on both sides in 4/4 | at(Q,Location): 4 | a, cap 50, n = 100,000 | 12.00 [12.00, 12.00] (12.00-12.00) | 4.00 [4.00, 4.00] (4.00-4.00) | of 4 |
| 3 | 4 violations in 600 pairs; 4 stored; 4 distinct cells, 4 in V*; same cell on both sides in 4/4 | at(Q,Location): 4 | a, cap 1000, n = 100,000 | 12.00 [12.00, 12.00] (12.00-12.00) | 4.00 [4.00, 4.00] (4.00-4.00) | of 4 |
| 3 | 4 violations in 600 pairs; 4 stored; 4 distinct cells, 4 in V*; same cell on both sides in 4/4 | at(Q,Location): 4 | b, whole run | 12.00 [12.00, 12.00] (12.00-12.00) | 4.00 [4.00, 4.00] (4.00-4.00) | of 4 |

Columns the log blames for the same conflicts: Table 10, candidate H, targets `reward` and `done`.

## Table 15. Final policy: 100 episodes at epsilon 0 after training

| passengers | failure | cells | share of the cells visited | rows in those cells | episodes that succeed | rows of `pickup` |
|---|---|---|---|---|---|---|
| 2 | on | V* (12 cells), in-scope rows | 0.00 [0.00, 0.00] (0.00-0.00) | 0.0 [0.0, 0.0] (0.0-0.0) | 1.00 [1.00, 1.00] (1.00-1.00) | 1663 [1626, 1700] (1560-1746) |
| 2 | off | V*-all (4 cells), all rows | 1.00 [1.00, 1.00] (1.00-1.00) | 200.0 [200.0, 200.0] (200.0-200.0) | 1.00 [1.00, 1.00] (1.00-1.00) | 1688 [1650, 1725] (1591-1791) |
| 3 | on | V* (12 cells), in-scope rows | 0.00 [0.00, 0.00] (0.00-0.00) | 0.0 [0.0, 0.0] (0.0-0.0) | 1.00 [1.00, 1.00] (1.00-1.00) | 2458 [2415, 2497] (2304-2574) |
| 3 | off | V*-all (4 cells), all rows | 1.00 [1.00, 1.00] (1.00-1.00) | 300.0 [300.0, 300.0] (300.0-300.0) | 1.00 [1.00, 1.00] (1.00-1.00) | 2541 [2476, 2610] (2392-2725) |

## Table 16. P8: the score (failure on, in-scope rows; lower is better)

Errors on own targets, held-out trajectories (20%). Size = kept columns not about P. Not part of the gate.

| source and setting | candidate | errors | size | score | unseen held-out rows | held-out rows | errors on summary targets (not in the score) |
|---|---|---|---|---|---|---|---|
| a, 2 passengers, cap 50, n = 100,000 | H | 151.0 [140.7, 160.2] (118.0-171.0) | 1 | 152.0 [141.5, 161.0] (119.0-172.0) | 0 [0, 0] (0-0) | 37512 [37355, 37677] (37078-37920) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 2 passengers, cap 50, n = 100,000 | H-json | 100.6 [93.8, 106.6] (78.0-114.0) | 1 | 101.6 [94.6, 107.8] (79.0-115.0) | 0 [0, 0] (0-0) | 37512 [37358, 37674] (37078-37920) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 2 passengers, cap 50, n = 100,000 | N | 50.4 [47.1, 53.4] (40.0-57.0) | 2 | 52.4 [49.1, 55.4] (42.0-59.0) | 0 [0, 0] (0-0) | 37512 [37357, 37672] (37078-37920) | 149.9 [143.1, 156.8] (132.0-169.0) |
| a, 2 passengers, cap 50, n = 100,000 | positive | 251.8 [234.9, 267.0] (198.0-285.0) | 1 | 252.8 [235.4, 268.0] (199.0-286.0) | 0 [0, 0] (0-0) | 37512 [37358, 37676] (37078-37920) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 2 passengers, cap 1000, n = 100,000 | H | 53.7 [51.0, 56.7] (48.0-62.0) | 1 | 54.7 [52.0, 57.7] (49.0-63.0) | 0 [0, 0] (0-0) | 17969 [15985, 19942] (13439-22839) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 2 passengers, cap 1000, n = 100,000 | H-json | 34.2 [32.6, 36.0] (30.0-38.0) | 1 | 35.2 [33.6, 37.0] (31.0-39.0) | 0 [0, 0] (0-0) | 17969 [15998, 19987] (13439-22839) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 2 passengers, cap 1000, n = 100,000 | N | 19.5 [18.3, 20.9] (17.0-24.0) | 2 | 21.5 [20.3, 22.9] (19.0-26.0) | 5 [3, 8] (2-12) | 17969 [15979, 19967] (13439-22839) | 49.0 [42.8, 55.9] (37.0-71.0) |
| a, 2 passengers, cap 1000, n = 100,000 | positive | 92.7 [87.6, 98.3] (83.0-110.0) | 1 | 93.7 [88.6, 99.4] (84.0-111.0) | 0 [0, 0] (0-0) | 17969 [15977, 19970] (13439-22839) | 0.0 [0.0, 0.0] (0.0-0.0) |
| b, 2 passengers, whole run | H | 1845.7 [1757.9, 1933.9] (1642.0-2060.0) | 1 | 1846.7 [1757.6, 1934.9] (1643.0-2061.0) | 0 [0, 0] (0-0) | 82260 [81867, 82666] (81311-83331) | 0.0 [0.0, 0.0] (0.0-0.0) |
| b, 2 passengers, whole run | H-json | 11.8 [8.8, 15.2] (4.0-22.0) | 1 | 12.8 [9.8, 16.2] (5.0-23.0) | 0 [0, 0] (0-0) | 82260 [81869, 82657] (81311-83331) | 0.0 [0.0, 0.0] (0.0-0.0) |
| b, 2 passengers, whole run | N | 1833.9 [1746.7, 1920.5] (1634.0-2048.0) | 2 | 1835.9 [1749.3, 1922.5] (1636.0-2050.0) | 13 [8, 18] (0-30) | 82260 [81881, 82656] (81311-83331) | 39.0 [31.0, 47.3] (19.0-63.0) |
| b, 2 passengers, whole run | positive | 280.8 [260.4, 302.7] (228.0-354.0) | 1 | 281.8 [261.4, 304.6] (229.0-355.0) | 0 [0, 0] (0-0) | 82260 [81876, 82655] (81311-83331) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 3 passengers, cap 50, n = 100,000 | H | 392.8 [375.1, 409.9] (346.0-434.0) | 1 | 393.8 [375.8, 410.7] (347.0-435.0) | 0 [0, 0] (0-0) | 54168 [53881, 54441] (53369-54753) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 3 passengers, cap 50, n = 100,000 | H-json | 315.2 [296.0, 333.0] (264.0-354.0) | 1 | 316.2 [297.0, 333.8] (265.0-355.0) | 0 [0, 0] (0-0) | 54168 [53881, 54441] (53369-54753) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 3 passengers, cap 50, n = 100,000 | N | 77.6 [73.7, 80.8] (65.0-82.0) | 2 | 79.6 [75.8, 82.8] (67.0-84.0) | 0 [0, 0] (0-0) | 54168 [53878, 54441] (53369-54753) | 320.7 [292.2, 346.3] (234.0-385.0) |
| a, 3 passengers, cap 50, n = 100,000 | positive | 547.8 [532.2, 564.1] (514.0-594.0) | 1 | 548.8 [533.2, 565.1] (515.0-595.0) | 0 [0, 0] (0-0) | 54168 [53879, 54447] (53369-54753) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 3 passengers, cap 1000, n = 100,000 | H | 118.7 [103.7, 135.0] (87.0-171.0) | 1 | 119.7 [104.7, 136.4] (88.0-172.0) | 0 [0, 0] (0-0) | 17656 [15425, 19812] (10096-24107) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 3 passengers, cap 1000, n = 100,000 | H-json | 92.6 [78.2, 108.8] (60.0-148.0) | 1 | 93.6 [79.2, 110.0] (61.0-149.0) | 0 [0, 0] (0-0) | 17656 [15435, 19795] (10096-24107) | 0.0 [0.0, 0.0] (0.0-0.0) |
| a, 3 passengers, cap 1000, n = 100,000 | N | 26.1 [24.2, 28.1] (22.0-31.0) | 2 | 28.1 [26.1, 30.1] (24.0-33.0) | 0 [0, 0] (0-0) | 17656 [15386, 19849] (10096-24107) | 120.5 [94.6, 150.5] (70.0-214.0) |
| a, 3 passengers, cap 1000, n = 100,000 | positive | 167.9 [152.6, 184.8] (139.0-221.0) | 1 | 168.9 [153.6, 186.0] (140.0-222.0) | 0 [0, 0] (0-0) | 17656 [15407, 19795] (10096-24107) | 0.0 [0.0, 0.0] (0.0-0.0) |
| b, 3 passengers, whole run | H | 2130.1 [2039.6, 2223.8] (1912.0-2349.0) | 1 | 2131.1 [2044.1, 2223.8] (1913.0-2350.0) | 0 [0, 0] (0-0) | 81420 [80757, 82104] (80037-82994) | 0.0 [0.0, 0.0] (0.0-0.0) |
| b, 3 passengers, whole run | H-json | 46.8 [42.2, 51.2] (34.0-56.0) | 1 | 47.8 [43.2, 52.2] (35.0-57.0) | 0 [0, 0] (0-0) | 81420 [80749, 82102] (80037-82994) | 0.0 [0.0, 0.0] (0.0-0.0) |
| b, 3 passengers, whole run | N | 2083.3 [1991.7, 2173.4] (1868.0-2295.0) | 2 | 2085.3 [1994.6, 2177.6] (1870.0-2297.0) | 0 [0, 0] (0-0) | 81420 [80757, 82095] (80037-82994) | 71.4 [60.7, 81.1] (42.0-91.0) |
| b, 3 passengers, whole run | positive | 342.9 [320.4, 362.1] (264.0-396.0) | 1 | 343.9 [321.1, 363.7] (265.0-397.0) | 0 [0, 0] (0-0) | 81420 [80760, 82092] (80037-82994) | 0.0 [0.0, 0.0] (0.0-0.0) |

