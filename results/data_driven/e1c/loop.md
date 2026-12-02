# E1c: the waiting loop on the stored rows

Git hash `7880252`; `uv run python scripts/data_driven_e1c.py --what loop`. Domain type: deterministic. Verdicts come from the conflict rule; a blame marked "tested" was chosen by the test among several variables.

E1b values are in brackets. Delay = step of the first addition in E1c minus that step in E1b, per seed, where both added something.

| source | passengers | failure | start | seeds with an addition | step of the first addition | delay against E1b (steps) | additions: direct / tested | wrong variables added | seeds with a cell with two outcomes left: any support, support two | final set = known answer | checks at which the loop waited, by reason (all seeds) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (b) | 2 | on | H | 10/10 [10/10] | 23200 [18600, 27700] (8000-38000) [18800 [15100, 22200] (8000-27000)] | 4400 [2000, 6900] (0-11000) | 10 / 0 [5 / 6] | 0 [1] | 0/10, 0/10 [0/10, 0/10] | 10/10 [9/10] | a direct blame was seen once; waiting for support two: 25; the test would run on fewer than the required rows: 12 |
| (b) | 2 | on | N2 | 0/10 [0/10] | none [none] | n/a | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | none |
| (b) | 2 | on | positive | 10/10 [10/10] | 8900 [7500, 10200] (5000-12000) [6000 [5100, 6900] (4000-8000)] | 2900 [2000, 3900] (1000-5000) | 20 / 0 [5 / 16] | 0 [1] | 0/10, 0/10 [0/10, 0/10] | 10/10 [9/10] | a direct blame was seen once; waiting for support two: 52; the test would run on fewer than the required rows: 16 |
| (b) | 2 | off | H | 0/10 [0/10] | none [none] | n/a | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | none |
| (b) | 2 | off | N2 | 0/10 [0/10] | none [none] | n/a | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | none |
| (b) | 2 | off | positive | 10/10 [10/10] | 10100 [9100, 11300] (8000-14000) [6300 [5600, 6900] (4000-8000)] | 3800 [2500, 5200] (0-8000) | 9 / 1 [1 / 9] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | a direct blame was seen once; waiting for support two: 27; the test would run on fewer than the required rows: 13 |
| (b) | 3 | on | H | 10/10 [10/10] | 23600 [19700, 27500] (14000-31000) [16700 [13400, 19700] (7000-22000)] | 6900 [3900, 9800] (0-14000) | 10 / 0 [2 / 8] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | a direct blame was seen once; waiting for support two: 42; the test would run on fewer than the required rows: 17 |
| (b) | 3 | on | N2 | 0/10 [0/10] | none [none] | n/a | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | none |
| (b) | 3 | on | positive | 10/10 [10/10] | 13000 [10800, 15400] (7000-19000) [7100 [5900, 8400] (4000-11000)] | 5900 [3500, 8500] (1000-14000) | 20 / 0 [3 / 18] | 0 [1] | 0/10, 0/10 [0/10, 0/10] | 10/10 [9/10] | a direct blame was seen once; waiting for support two: 92; the test would run on fewer than the required rows: 26 |
| (b) | 3 | off | H | 0/10 [0/10] | none [none] | n/a | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | none |
| (b) | 3 | off | N2 | 0/10 [0/10] | none [none] | n/a | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | none |
| (b) | 3 | off | positive | 10/10 [10/10] | 16500 [13400, 19800] (9000-27000) [7200 [5900, 8700] (5000-11000)] | 9300 [6300, 12500] (3000-17000) | 9 / 1 [0 / 10] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | a direct blame was seen once; waiting for support two: 50; the test would run on fewer than the required rows: 44 |
| (a) | 2 | on | H | 10/10 [10/10] | 2900 [2200, 3500] (1000-4000) [2700 [2100, 3300] (1000-4000)] | 200 [0, 500] (0-1000) | 10 / 0 [8 / 2] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | a direct blame was seen once; waiting for support two: 4 |
| (a) | 2 | on | N2 | 0/10 [0/10] | none [none] | n/a | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | none |
| (a) | 2 | on | positive | 10/10 [10/10] | 2200 [1800, 2600] (1000-3000) [2000 [1600, 2400] (1000-3000)] | 200 [0, 500] (0-1000) | 20 / 0 [15 / 5] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | a direct blame was seen once; waiting for support two: 8 |
| (a) | 2 | off | H | 0/10 [0/10] | none [none] | n/a | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | none |
| (a) | 2 | off | N2 | 0/10 [0/10] | none [none] | n/a | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | none |
| (a) | 2 | off | positive | 10/10 [10/10] | 2400 [2000, 2800] (2000-4000) [2200 [1800, 2600] (1000-3000)] | 200 [0, 500] (0-1000) | 10 / 0 [8 / 2] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | a direct blame was seen once; waiting for support two: 3 |
| (a) | 3 | on | H | 10/10 [10/10] | 3300 [2800, 3800] (2000-5000) [3300 [2800, 3800] (2000-5000)] | 0 [0, 0] (0-0) | 10 / 0 [10 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | none |
| (a) | 3 | on | N2 | 0/10 [0/10] | none [none] | n/a | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | none |
| (a) | 3 | on | positive | 10/10 [10/10] | 3000 [2700, 3300] (2000-4000) [2500 [2100, 2900] (1000-3000)] | 500 [0, 1000] (0-2000) | 20 / 0 [17 / 3] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | a direct blame was seen once; waiting for support two: 3; the test would run on fewer than the required rows: 2 |
| (a) | 3 | off | H | 0/10 [0/10] | none [none] | n/a | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | none |
| (a) | 3 | off | N2 | 0/10 [0/10] | none [none] | n/a | 0 / 0 [0 / 0] | 0 [0] | 0/10, 0/10 [0/10, 0/10] | 10/10 [10/10] | none |
| (a) | 3 | off | positive | 10/10 [10/10] | 3100 [2600, 3600] (1000-4000) [2200 [1600, 2800] (1000-4000)] | 900 [400, 1400] (0-2000) | 10 / 0 [5 / 6] | 0 [1] | 0/10, 0/10 [0/10, 0/10] | 10/10 [9/10] | a direct blame was seen once; waiting for support two: 6; the test would run on fewer than the required rows: 3 |

## Per seed: learner's log, failure on, start H (Claim A)

| passengers | seed | step of the first conflict with support two | step of the first addition [E1b] | delay | blamed (how, support) [E1b] | later additions | checks at which the loop waited | cells with two outcomes left, any / support two | final set = known answer |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 0 | 22188 | 23000 [23000] | 0 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (direct)] | none | 0 | 0 / 0 | yes |
| 2 | 1 | 11318 | 21000 [12000] | 9000 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (tested)] | none | 7 | 0 / 0 | yes |
| 2 | 2 | 21329 | 28000 [22000] | 6000 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (tested)] | none | 5 | 0 / 0 | yes |
| 2 | 3 | 22279 | 23000 [23000] | 0 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (direct)] | none | 0 | 0 / 0 | yes |
| 2 | 4 | 13303 | 22000 [14000] | 8000 | others:on_agent_cell (direct, support 2) [others:required (tested)] | none | 8 | 0 / 0 | yes |
| 2 | 5 | 26394 | 38000 [27000] | 11000 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (tested)] | none | 9 | 0 / 0 | yes |
| 2 | 6 | 18260 | 19000 [19000] | 0 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (direct)] | none | 0 | 0 / 0 | yes |
| 2 | 7 | 15529 | 21000 [16000] | 5000 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (tested)] | none | 3 | 0 / 0 | yes |
| 2 | 8 | 7517 | 8000 [8000] | 0 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (direct)] | none | 0 | 0 / 0 | yes |
| 2 | 9 | 23110 | 29000 [24000] | 5000 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (tested)] | none | 5 | 0 / 0 | yes |
| 3 | 0 | 21467 | 31000 [22000] | 9000 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (tested)] | none | 7 | 0 / 0 | yes |
| 3 | 1 | 13766 | 14000 [14000] | 0 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (direct)] | none | 0 | 0 / 0 | yes |
| 3 | 2 | 10345 | 23000 [11000] | 12000 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (tested)] | none | 10 | 0 / 0 | yes |
| 3 | 3 | 11867 | 15000 [12000] | 3000 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (tested)] | none | 3 | 0 / 0 | yes |
| 3 | 4 | 18486 | 19000 [19000] | 0 | others:on_agent_cell (direct, support 3) [others:on_agent_cell (direct)] | none | 0 | 0 / 0 | yes |
| 3 | 5 | 6315 | 21000 [7000] | 14000 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (tested)] | none | 11 | 0 / 0 | yes |
| 3 | 6 | 20641 | 31000 [21000] | 10000 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (tested)] | none | 9 | 0 / 0 | yes |
| 3 | 7 | 17866 | 21000 [18000] | 3000 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (tested)] | none | 3 | 0 / 0 | yes |
| 3 | 8 | 20036 | 31000 [21000] | 10000 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (tested)] | none | 9 | 0 / 0 | yes |
| 3 | 9 | 21032 | 30000 [22000] | 8000 | others:on_agent_cell (direct, support 2) [others:on_agent_cell (tested)] | none | 7 | 0 / 0 | yes |

- Prediction w1 HELD: learner, failure on, start H: others:on_agent_cell by a direct blame, nothing else, no conflict left, final set = answer, in every seed.
- Prediction w2 HELD: learner, failure off, start H: nothing added.
- Prediction w3 HELD: start N2: nothing added, learner and random logs.
- Prediction w4 HELD: start positive control: at(P,Location) added, no wrong variable, final set = answer, learner and random logs.
- Prediction w5 HELD: random logs at cap 50, start H: as w1 with failure on and as w2 with failure off.
- Prediction w6 HELD: no wrong variable in any of the 180 loops (0 added).

Time per loop: mean 0.8 s, largest 2.1 s.

Wall time 19 s.
