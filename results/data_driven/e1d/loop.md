# E1d: the waiting loop of E1c on new seeds

Git hash `b07890e`; `uv run python scripts/data_driven_e1d.py `; seeds [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009]. Domain type: deterministic. Verdicts come from the conflict rule; a blame marked "tested" was chosen by the test among several variables.

E1c's values (seeds 0 to 9) are in brackets. `x/10` counts seeds.

| source | passengers | failure | start | seeds with an addition | step of the first conflict with support two | step of the first addition | additions: direct / tested | wrong variables added | seeds with a cell with two outcomes left: any support, support two | final set = known answer | checks at which the loop waited (all seeds), by reason |
|---|---|---|---|---|---|---|---|---|---|---|---|
| learner | 2 | on | H | 10/10 [10/10] | 19506 [14197, 25649] (6355-41216) [18123 [14457, 21492] (7517-26394)] | 24600 [19800, 30100] (14000-42000) [23200 [18700, 27800] (8000-38000)] | 10 / 0 [10 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 41 [37]: a direct blame was seen once; waiting for support two: 33; the test would run on fewer than the required rows: 8 |
| learner | 2 | on | N2 | 0/10 [0/10] | n/a [n/a] | none [none] | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 0 [0]: none |
| learner | 2 | on | positive | 10/10 [10/10] | 5371 [4638, 6198] (3676-8113) [5278 [4500, 6094] (3330-7490)] | 11100 [10100, 12100] (8000-14000) [8900 [7500, 10200] (5000-12000)] | 20 / 0 [20 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 90 [68]: a direct blame was seen once; waiting for support two: 72; the test would run on fewer than the required rows: 18 |
| learner | 2 | off | H | 0/10 [0/10] | n/a [n/a] | none [none] | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 0 [0]: none |
| learner | 2 | off | N2 | 0/10 [0/10] | n/a [n/a] | none [none] | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 0 [0]: none |
| learner | 2 | off | positive | 10/10 [10/10] | 5485 [4641, 6452] (3667-8617) [5475 [4809, 6166] (3724-7603)] | 9500 [8000, 11100] (6000-15000) [10100 [9100, 11300] (8000-14000)] | 9 / 1 [9 / 1] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 33 [40]: a direct blame was seen once; waiting for support two: 23; the test would run on fewer than the required rows: 10 |
| learner | 3 | on | H | 10/10 [10/10] | 16120 [13039, 19165] (8618-25428) [16182 [12936, 19052] (6315-21467)] | 21300 [17300, 24900] (9000-32000) [23600 [19600, 27500] (14000-31000)] | 9 / 1 [10 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 43 [59]: a direct blame was seen once; waiting for support two: 29; the test would run on fewer than the required rows: 14 |
| learner | 3 | on | N2 | 0/10 [0/10] | n/a [n/a] | none [none] | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 0 [0]: none |
| learner | 3 | on | positive | 10/10 [10/10] | 6253 [5447, 7062] (3937-8551) [6219 [4877, 7591] (3038-10132)] | 13100 [10600, 15902] (8000-22000) [13000 [10800, 15400] (7000-19000)] | 19 / 1 [20 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 105 [118]: a direct blame was seen once; waiting for support two: 77; the test would run on fewer than the required rows: 28 |
| learner | 3 | off | H | 0/10 [0/10] | n/a [n/a] | none [none] | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 0 [0]: none |
| learner | 3 | off | N2 | 0/10 [0/10] | n/a [n/a] | none [none] | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 0 [0]: none |
| learner | 3 | off | positive | 10/10 [10/10] | 6120 [5242, 6896] (3189-7439) [6363 [5098, 7777] (3789-10045)] | 12700 [11200, 14000] (8000-16000) [16500 [13300, 19800] (9000-27000)] | 9 / 1 [9 / 1] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 59 [94]: a direct blame was seen once; waiting for support two: 25; the test would run on fewer than the required rows: 34 |
| random, cap 50 | 2 | on | H | 10/10 [10/10] | 2874 [2287, 3605] (1822-5427) [1939 [1404, 2519] (868-3575)] | 3700 [2900, 4600] (2000-6000) [2900 [2300, 3500] (1000-4000)] | 10 / 0 [10 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 5 [4]: a direct blame was seen once; waiting for support two: 4; the test would run on fewer than the required rows: 1 |
| random, cap 50 | 2 | on | N2 | 0/10 [0/10] | n/a [n/a] | none [none] | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 0 [0]: none |
| random, cap 50 | 2 | on | positive | 10/10 [10/10] | 1987 [1452, 2803] (992-5307) [1510 [1227, 1801] (868-2312)] | 2600 [2000, 3400] (2000-6000) [2200 [1800, 2600] (1000-3000)] | 20 / 0 [20 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 8 [8]: a direct blame was seen once; waiting for support two: 7; the test would run on fewer than the required rows: 1 |
| random, cap 50 | 2 | off | H | 0/10 [0/10] | n/a [n/a] | none [none] | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 0 [0]: none |
| random, cap 50 | 2 | off | N2 | 0/10 [0/10] | n/a [n/a] | none [none] | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 0 [0]: none |
| random, cap 50 | 2 | off | positive | 10/10 [10/10] | 1759 [1243, 2490] (844-4673) [1543 [1205, 1911] (797-2615)] | 2500 [1900, 3200] (1000-5000) [2400 [2000, 2800] (2000-4000)] | 10 / 0 [10 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 3 [3]: a direct blame was seen once; waiting for support two: 3 |
| random, cap 50 | 3 | on | H | 10/10 [10/10] | 2645 [1627, 3872] (493-6096) [2907 [2427, 3431] (1619-4642)] | 3600 [2600, 4800] (1000-7000) [3300 [2800, 3800] (2000-5000)] | 10 / 0 [10 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 2 [0]: a direct blame was seen once; waiting for support two: 2 |
| random, cap 50 | 3 | on | N2 | 0/10 [0/10] | n/a [n/a] | none [none] | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 0 [0]: none |
| random, cap 50 | 3 | on | positive | 10/10 [10/10] | 1651 [1260, 2033] (493-2421) [2020 [1482, 2515] (416-2976)] | 3100 [2300, 4000] (1000-6000) [3000 [2700, 3300] (2000-4000)] | 20 / 0 [20 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 12 [5]: a direct blame was seen once; waiting for support two: 10; the test would run on fewer than the required rows: 2 |
| random, cap 50 | 3 | off | H | 0/10 [0/10] | n/a [n/a] | none [none] | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 0 [0]: none |
| random, cap 50 | 3 | off | N2 | 0/10 [0/10] | n/a [n/a] | none [none] | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 0 [0]: none |
| random, cap 50 | 3 | off | positive | 10/10 [10/10] | 1633 [1217, 2041] (560-2421) [1787 [1236, 2376] (416-3509)] | 3400 [2700, 4200] (2000-6000) [3100 [2500, 3600] (1000-4000)] | 10 / 0 [10 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | 11 [9]: a direct blame was seen once; waiting for support two: 9; the test would run on fewer than the required rows: 2 |

## Per seed: learner's log, failure on, start H (Claim A)

| passengers | seed | step of the first conflict with support two | step of the first addition | blamed (how, support) | later additions | checks at which the loop waited | cells with two outcomes left, any / support two | final set = known answer |
|---|---|---|---|---|---|---|---|---|
| 2 | 1000 | 23255 | 37000 | others:on_agent_cell (direct, support 2) | none | 13 | 0 / 0 | yes |
| 2 | 1001 | 21227 | 22000 | others:on_agent_cell (direct, support 2) | none | 0 | 0 / 0 | yes |
| 2 | 1002 | 6355 | 14000 | others:on_agent_cell (direct, support 2) | none | 4 | 0 / 0 | yes |
| 2 | 1003 | 11130 | 27000 | others:on_agent_cell (direct, support 2) | none | 15 | 0 / 0 | yes |
| 2 | 1004 | 24806 | 25000 | others:on_agent_cell (direct, support 2) | none | 0 | 0 / 0 | yes |
| 2 | 1005 | 13984 | 18000 | others:on_agent_cell (direct, support 2) | none | 3 | 0 / 0 | yes |
| 2 | 1006 | 15660 | 16000 | others:on_agent_cell (direct, support 2) | none | 0 | 0 / 0 | yes |
| 2 | 1007 | 23977 | 24000 | others:on_agent_cell (direct, support 4) | none | 0 | 0 / 0 | yes |
| 2 | 1008 | 41216 | 42000 | others:on_agent_cell (direct, support 2) | none | 0 | 0 / 0 | yes |
| 2 | 1009 | 13454 | 21000 | others:on_agent_cell (direct, support 2) | none | 6 | 0 / 0 | yes |
| 3 | 1000 | 19297 | 22000 | others:on_agent_cell (direct, support 2) | none | 2 | 0 / 0 | yes |
| 3 | 1001 | 21625 | 22000 | others:on_agent_cell (direct, support 2) | none | 0 | 0 / 0 | yes |
| 3 | 1002 | 16787 | 22000 | others:on_agent_cell (direct, support 3) | none | 5 | 0 / 0 | yes |
| 3 | 1003 | 16527 | 24000 | others:on_agent_cell (direct, support 2) | none | 7 | 0 / 0 | yes |
| 3 | 1004 | 8618 | 9000 | others:on_agent_cell (direct, support 2) | none | 0 | 0 / 0 | yes |
| 3 | 1005 | 25428 | 26000 | others:on_agent_cell (direct, support 3) | none | 0 | 0 / 0 | yes |
| 3 | 1006 | 15744 | 32000 | others:on_agent_cell (direct, support 2) | none | 15 | 0 / 0 | yes |
| 3 | 1007 | 13446 | 21000 | others:on_agent_cell (direct, support 2) | none | 5 | 0 / 0 | yes |
| 3 | 1008 | 9008 | 12000 | others:on_agent_cell (direct, support 2) | none | 2 | 0 / 0 | yes |
| 3 | 1009 | 14725 | 23000 | others:on_agent_cell (tested, support None) | none | 7 | 0 / 0 | yes |

## Every addition chosen by the test

| source | passengers | failure | seed | start | variable | step | rows the test ran on |
|---|---|---|---|---|---|---|---|
| learner | 2 | off | 1008 | positive | at(P,Location) | 9000 | 56 |
| learner | 3 | on | 1009 | H | others:on_agent_cell | 23000 | 58 |
| learner | 3 | on | 1009 | positive | others:on_agent_cell | 23000 | 58 |
| learner | 3 | off | 1003 | positive | at(P,Location) | 16000 | 51 |

- Prediction w1 FAILED: learner, failure on, start H: others:on_agent_cell by a direct blame, nothing else, no conflict left, final set = answer, in every seed.
- Prediction w2 HELD: learner, failure off, start H: nothing added.
- Prediction w3 HELD: start N2: nothing added, learner and random logs.
- Prediction w4 HELD: start positive control: at(P,Location) added, no wrong variable, final set = answer, learner and random logs.
- Prediction w5 HELD: random logs at cap 50, start H: as w1 with failure on and as w2 with failure off.
- Prediction w6 HELD: no wrong variable in any of the 240 loops (0 added).

Time per loop: mean 0.8 s, largest 2.2 s. Wall time 20 s.

