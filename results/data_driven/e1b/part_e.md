## Part e. The loop on the log, fed in order (in-scope rows; cell-based; checked every 1,000 steps)

Git hash `3c25bb3`; `uv run python scripts/data_driven_e1b.py --part e`; wall time 327.6 s. Domain type: deterministic.


Rule that produced the verdicts: the conflict rule. A cell with two outcomes and support two is wrong; a blame is direct when the conflicting rows differ in exactly one variable outside K.

| source | passengers | failure | start | what the loop added, in order (seeds) | step of the first conflict with support two | step of the first addition | support of the blames acted on, min-max | seeds with a conflict left at the end | checks without an addition (not explained) | final set equals the known answer |
|---|---|---|---|---|---|---|---|---|---|---|
| (b) | 2 | on | H | others:on_agent_cell (direct): 4; others:on_agent_cell (tested): 5; others:required (tested) then others:on_agent_cell (direct): 1 | 18123 [14454, 21514] (7517-26394); in 10/10 | 18800 [15100, 22200] (8000-27000) | 2-2 | 0/10 (0 cells) | 0 | 9/10 |
| (b) | 2 | on | N2 | nothing: 10 | none | n/a | n/a | 0/10 (0 cells) | 0 | 10/10 |
| (b) | 2 | on | positive | at(P,Location) (tested) then others:on_agent_cell (direct): 4; at(P,Location) (tested) then others:on_agent_cell (tested): 5; at(P,Location) (tested) then others:required (tested) then others:on_agent_cell (direct): 1 | 5278 [4491, 6079] (3330-7490); in 10/10 | 6000 [5100, 6900] (4000-8000) | 2-2 | 0/10 (0 cells) | 0 | 9/10 |
| (b) | 2 | off | H | nothing: 10 | none | n/a | n/a | 0/10 (0 cells) | 0 | 10/10 |
| (b) | 2 | off | N2 | nothing: 10 | none | n/a | n/a | 0/10 (0 cells) | 0 | 10/10 |
| (b) | 2 | off | positive | at(P,Location) (direct): 1; at(P,Location) (tested): 9 | 5475 [4817, 6162] (3724-7603); in 10/10 | 6300 [5600, 6900] (4000-8000) | 2-2 | 0/10 (0 cells) | 2 | 10/10 |
| (b) | 3 | on | H | others:on_agent_cell (direct): 2; others:on_agent_cell (tested): 8 | 16182 [12967, 19101] (6315-21467); in 10/10 | 16700 [13500, 19700] (7000-22000) | 2-3 | 0/10 (0 cells) | 0 | 10/10 |
| (b) | 3 | on | N2 | nothing: 10 | none | n/a | n/a | 0/10 (0 cells) | 0 | 10/10 |
| (b) | 3 | on | positive | at(P,Location) (tested) then others:on_agent_cell (direct): 1; at(P,Location) (tested) then others:on_agent_cell (tested): 7; dest(P,Location) (tested) then at(P,Location) (direct) then others:on_agent_cell (direct): 1; others:on_agent_cell (tested) then at(P,Location) (tested): 1 | 6219 [4869, 7614] (3038-10132); in 10/10 | 7100 [5900, 8400] (4000-11000) | 2-5 | 0/10 (0 cells) | 3 | 9/10 |
| (b) | 3 | off | H | nothing: 10 | none | n/a | n/a | 0/10 (0 cells) | 0 | 10/10 |
| (b) | 3 | off | N2 | nothing: 10 | none | n/a | n/a | 0/10 (0 cells) | 0 | 10/10 |
| (b) | 3 | off | positive | at(P,Location) (tested): 10 | 6363 [5074, 7804] (3789-10045); in 10/10 | 7200 [5900, 8700] (5000-11000) | n/a | 0/10 (0 cells) | 1 | 10/10 |

| source | passengers | failure | start | what the loop added, in order (seeds) | step of the first conflict with support two | step of the first addition | support of the blames acted on, min-max | seeds with a conflict left at the end | checks without an addition (not explained) | final set equals the known answer |
|---|---|---|---|---|---|---|---|---|---|---|
| (a) | 2 | on | H | others:on_agent_cell (direct): 8; others:on_agent_cell (tested): 2 | 1939 [1406, 2520] (868-3575); in 10/10 | 2700 [2200, 3200] (1000-4000) | 2-6 | 0/10 (0 cells) | 2 | 10/10 |
| (a) | 2 | on | N2 | nothing: 10 | none | n/a | n/a | 0/10 (0 cells) | 0 | 10/10 |
| (a) | 2 | on | positive | at(P,Location) (direct) then others:on_agent_cell (direct): 4; at(P,Location) (direct) then others:on_agent_cell (tested): 2; at(P,Location) (tested) then others:on_agent_cell (direct): 2; others:on_agent_cell (direct) then at(P,Location) (direct): 1; others:on_agent_cell (direct) then at(P,Location) (tested): 1 | 1510 [1230, 1805] (868-2312); in 10/10 | 2000 [1600, 2400] (1000-3000) | 2-6 | 0/10 (0 cells) | 3 | 10/10 |
| (a) | 2 | off | H | nothing: 10 | none | n/a | n/a | 0/10 (0 cells) | 0 | 10/10 |
| (a) | 2 | off | N2 | nothing: 10 | none | n/a | n/a | 0/10 (0 cells) | 0 | 10/10 |
| (a) | 2 | off | positive | at(P,Location) (direct): 8; at(P,Location) (tested): 2 | 1543 [1194, 1900] (797-2615); in 10/10 | 2200 [1800, 2502] (1000-3000) | 2-5 | 0/10 (0 cells) | 1 | 10/10 |
| (a) | 3 | on | H | others:on_agent_cell (direct): 10 | 2907 [2425, 3433] (1619-4642); in 10/10 | 3300 [2800, 3800] (2000-5000) | 2-4 | 0/10 (0 cells) | 0 | 10/10 |
| (a) | 3 | on | N2 | nothing: 10 | none | n/a | n/a | 0/10 (0 cells) | 0 | 10/10 |
| (a) | 3 | on | positive | at(P,Location) (direct) then others:on_agent_cell (direct): 5; others:on_agent_cell (direct) then at(P,Location) (direct): 2; others:on_agent_cell (tested) then at(P,Location) (direct): 3 | 2020 [1485, 2514] (416-2976); in 10/10 | 2500 [2100, 2900] (1000-3000) | 2-5 | 0/10 (0 cells) | 0 | 10/10 |
| (a) | 3 | off | H | nothing: 10 | none | n/a | n/a | 0/10 (0 cells) | 0 | 10/10 |
| (a) | 3 | off | N2 | nothing: 10 | none | n/a | n/a | 0/10 (0 cells) | 0 | 10/10 |
| (a) | 3 | off | positive | at(P,Location) (direct): 4; at(P,Location) (tested): 5; others:on_agent_cell (tested) then at(P,Location) (direct): 1 | 1787 [1238, 2362] (416-3509); in 10/10 | 2200 [1600, 2800] (1000-4000) | 2-5 | 0/10 (0 cells) | 0 | 9/10 |

### Per seed: source (b), failure on, start H (Claim A)

| passengers | seed | step of the first conflict with support two | step of the check that acted | blamed (how, support) | cells with support two at that check | set after each addition | cells with two outcomes left, any / support two | final set = known answer |
|---|---|---|---|---|---|---|---|---|
| 2 | 0 | 22188 | 23000 | others:on_agent_cell (direct, support 2) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 2 | 1 | 11318 | 12000 | others:on_agent_cell (tested, support None) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 2 | 2 | 21329 | 22000 | others:on_agent_cell (tested, support None) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 2 | 3 | 22279 | 23000 | others:on_agent_cell (direct, support 2) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 2 | 4 | 13303 | 14000 | others:required (tested, support None) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:required; at(taxi,Location), at(P,Location), in(P,taxi), others:required, others:on_agent_cell | 0 / 0 | no |
| 2 | 5 | 26394 | 27000 | others:on_agent_cell (tested, support None) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 2 | 6 | 18260 | 19000 | others:on_agent_cell (direct, support 2) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 2 | 7 | 15529 | 16000 | others:on_agent_cell (tested, support None) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 2 | 8 | 7517 | 8000 | others:on_agent_cell (direct, support 2) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 2 | 9 | 23110 | 24000 | others:on_agent_cell (tested, support None) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 3 | 0 | 21467 | 22000 | others:on_agent_cell (tested, support None) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 3 | 1 | 13766 | 14000 | others:on_agent_cell (direct, support 2) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 3 | 2 | 10345 | 11000 | others:on_agent_cell (tested, support None) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 3 | 3 | 11867 | 12000 | others:on_agent_cell (tested, support None) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 3 | 4 | 18486 | 19000 | others:on_agent_cell (direct, support 3) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 3 | 5 | 6315 | 7000 | others:on_agent_cell (tested, support None) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 3 | 6 | 20641 | 21000 | others:on_agent_cell (tested, support None) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 3 | 7 | 17866 | 18000 | others:on_agent_cell (tested, support None) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 3 | 8 | 20036 | 21000 | others:on_agent_cell (tested, support None) | 2 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |
| 3 | 9 | 21032 | 22000 | others:on_agent_cell (tested, support None) | 1 | at(taxi,Location), at(P,Location), in(P,taxi), others:on_agent_cell | 0 / 0 | yes |

### Per-target blames of H over the whole log (reported, not acted on)

| source | passengers | failure | target | rule | kind | variables | seeds | support, min-median-max |
|---|---|---|---|---|---|---|---|---|
| (a) | 2 | off | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 239-250-265 |
| (a) | 2 | on | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 213-228-246 |
| (a) | 2 | on | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 239-250-265 |
| (a) | 2 | on | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 213-228-246 |
| (a) | 3 | off | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 322-366-376 |
| (a) | 3 | on | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 108-128-153 |
| (a) | 3 | on | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 322-366-376 |
| (a) | 3 | on | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 108-128-153 |
| (b) | 2 | off | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 1054-1078-1092 |
| (b) | 2 | on | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 8-12-16 |
| (b) | 2 | on | `done` | exact conflict rule | jointly blamed | `dest(P,Location) & others:on_agent_cell` | 7/10 | 1-2-4 |
| (b) | 2 | on | `done` | exact conflict rule | jointly blamed | `others:required & others:on_agent_cell & others:count` | 3/10 | 1-1-1 |
| (b) | 2 | on | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 1049-1080-1106 |
| (b) | 2 | on | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 8-12-16 |
| (b) | 2 | on | `reward` | exact conflict rule | jointly blamed | `dest(P,Location) & others:on_agent_cell` | 7/10 | 1-2-4 |
| (b) | 2 | on | `reward` | exact conflict rule | jointly blamed | `others:required & others:on_agent_cell & others:count` | 3/10 | 1-1-1 |
| (b) | 3 | off | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 1093-1186-1256 |
| (b) | 3 | on | `done` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 59-68-71 |
| (b) | 3 | on | `done` | exact conflict rule | jointly blamed | `others:on_agent_cell & others:count` | 1/10 | 1-1-1 |
| (b) | 3 | on | `next:at(P,Location)` | exact conflict rule | blamed | `at(taxi,Location)` | 10/10 | 1074-1100-1132 |
| (b) | 3 | on | `reward` | exact conflict rule | blamed | `others:on_agent_cell` | 10/10 | 59-68-71 |
| (b) | 3 | on | `reward` | exact conflict rule | jointly blamed | `others:on_agent_cell & others:count` | 1/10 | 1-1-1 |

### G and p-values for H over the whole log (reported apart; they change no verdict)

Result of five draws of the independence test on all rows, per own target and variable outside its parents; summed over passenger counts and seeds.

| source | failure | target | variable | result of the five p-values | logs |
|---|---|---|---|---|---|
| (a) | off | `done` | `delivered(P)` | n/a | 20 |
| (a) | off | `done` | `dest(P,Location)` | n/a | 20 |
| (a) | off | `done` | `others:count` | n/a | 20 |
| (a) | off | `done` | `others:on_agent_cell` | n/a | 20 |
| (a) | off | `done` | `others:required` | n/a | 20 |
| (a) | off | `next:at(P,Location)` | `at(taxi,Location)` | rejects | 20 |
| (a) | off | `next:at(P,Location)` | `delivered(P)` | n/a | 20 |
| (a) | off | `next:at(P,Location)` | `dest(P,Location)` | does not reject | 20 |
| (a) | off | `next:at(P,Location)` | `in(P,taxi)` | n/a | 20 |
| (a) | off | `next:at(P,Location)` | `others:count` | does not reject | 4 |
| (a) | off | `next:at(P,Location)` | `others:count` | n/a | 11 |
| (a) | off | `next:at(P,Location)` | `others:count` | rejects | 5 |
| (a) | off | `next:at(P,Location)` | `others:on_agent_cell` | does not reject | 10 |
| (a) | off | `next:at(P,Location)` | `others:on_agent_cell` | rejects | 10 |
| (a) | off | `next:at(P,Location)` | `others:required` | does not reject | 3 |
| (a) | off | `next:at(P,Location)` | `others:required` | n/a | 16 |
| (a) | off | `next:at(P,Location)` | `others:required` | rejects | 1 |
| (a) | off | `next:at(taxi,Location)` | `at(P,Location)` | n/a | 20 |
| (a) | off | `next:at(taxi,Location)` | `delivered(P)` | n/a | 20 |
| (a) | off | `next:at(taxi,Location)` | `dest(P,Location)` | n/a | 20 |
| (a) | off | `next:at(taxi,Location)` | `in(P,taxi)` | n/a | 20 |
| (a) | off | `next:at(taxi,Location)` | `others:count` | n/a | 20 |
| (a) | off | `next:at(taxi,Location)` | `others:on_agent_cell` | n/a | 20 |
| (a) | off | `next:at(taxi,Location)` | `others:required` | n/a | 20 |
| (a) | off | `next:in(P,taxi)` | `delivered(P)` | n/a | 20 |
| (a) | off | `next:in(P,taxi)` | `dest(P,Location)` | n/a | 20 |
| (a) | off | `next:in(P,taxi)` | `others:count` | n/a | 20 |
| (a) | off | `next:in(P,taxi)` | `others:on_agent_cell` | n/a | 20 |
| (a) | off | `next:in(P,taxi)` | `others:required` | n/a | 20 |
| (a) | off | `reward` | `delivered(P)` | n/a | 20 |
| (a) | off | `reward` | `dest(P,Location)` | n/a | 20 |
| (a) | off | `reward` | `others:count` | n/a | 20 |
| (a) | off | `reward` | `others:on_agent_cell` | n/a | 20 |
| (a) | off | `reward` | `others:required` | n/a | 20 |
| (a) | on | `done` | `delivered(P)` | n/a | 20 |
| (a) | on | `done` | `dest(P,Location)` | borderline | 2 |
| (a) | on | `done` | `dest(P,Location)` | does not reject | 8 |
| (a) | on | `done` | `dest(P,Location)` | rejects | 10 |
| (a) | on | `done` | `others:count` | does not reject | 7 |
| (a) | on | `done` | `others:count` | n/a | 13 |
| (a) | on | `done` | `others:on_agent_cell` | rejects | 20 |
| (a) | on | `done` | `others:required` | does not reject | 2 |
| (a) | on | `done` | `others:required` | n/a | 18 |
| (a) | on | `next:at(P,Location)` | `at(taxi,Location)` | rejects | 20 |
| (a) | on | `next:at(P,Location)` | `delivered(P)` | n/a | 20 |
| (a) | on | `next:at(P,Location)` | `dest(P,Location)` | does not reject | 20 |
| (a) | on | `next:at(P,Location)` | `in(P,taxi)` | n/a | 20 |
| (a) | on | `next:at(P,Location)` | `others:count` | does not reject | 4 |
| (a) | on | `next:at(P,Location)` | `others:count` | n/a | 11 |
| (a) | on | `next:at(P,Location)` | `others:count` | rejects | 5 |
| (a) | on | `next:at(P,Location)` | `others:on_agent_cell` | does not reject | 10 |
| (a) | on | `next:at(P,Location)` | `others:on_agent_cell` | rejects | 10 |
| (a) | on | `next:at(P,Location)` | `others:required` | does not reject | 3 |
| (a) | on | `next:at(P,Location)` | `others:required` | n/a | 16 |
| (a) | on | `next:at(P,Location)` | `others:required` | rejects | 1 |
| (a) | on | `next:at(taxi,Location)` | `at(P,Location)` | n/a | 20 |
| (a) | on | `next:at(taxi,Location)` | `delivered(P)` | n/a | 20 |
| (a) | on | `next:at(taxi,Location)` | `dest(P,Location)` | n/a | 20 |
| (a) | on | `next:at(taxi,Location)` | `in(P,taxi)` | n/a | 20 |
| (a) | on | `next:at(taxi,Location)` | `others:count` | n/a | 20 |
| (a) | on | `next:at(taxi,Location)` | `others:on_agent_cell` | n/a | 20 |
| (a) | on | `next:at(taxi,Location)` | `others:required` | n/a | 20 |
| (a) | on | `next:in(P,taxi)` | `delivered(P)` | n/a | 20 |
| (a) | on | `next:in(P,taxi)` | `dest(P,Location)` | n/a | 20 |
| (a) | on | `next:in(P,taxi)` | `others:count` | n/a | 20 |
| (a) | on | `next:in(P,taxi)` | `others:on_agent_cell` | n/a | 20 |
| (a) | on | `next:in(P,taxi)` | `others:required` | n/a | 20 |
| (a) | on | `reward` | `delivered(P)` | n/a | 20 |
| (a) | on | `reward` | `dest(P,Location)` | borderline | 1 |
| (a) | on | `reward` | `dest(P,Location)` | does not reject | 9 |
| (a) | on | `reward` | `dest(P,Location)` | rejects | 10 |
| (a) | on | `reward` | `others:count` | does not reject | 7 |
| (a) | on | `reward` | `others:count` | n/a | 13 |
| (a) | on | `reward` | `others:on_agent_cell` | rejects | 20 |
| (a) | on | `reward` | `others:required` | does not reject | 2 |
| (a) | on | `reward` | `others:required` | n/a | 18 |
| (b) | off | `done` | `delivered(P)` | n/a | 20 |
| (b) | off | `done` | `dest(P,Location)` | n/a | 20 |
| (b) | off | `done` | `others:count` | n/a | 20 |
| (b) | off | `done` | `others:on_agent_cell` | n/a | 20 |
| (b) | off | `done` | `others:required` | n/a | 20 |
| (b) | off | `next:at(P,Location)` | `at(taxi,Location)` | rejects | 20 |
| (b) | off | `next:at(P,Location)` | `delivered(P)` | n/a | 20 |
| (b) | off | `next:at(P,Location)` | `dest(P,Location)` | rejects | 20 |
| (b) | off | `next:at(P,Location)` | `in(P,taxi)` | n/a | 20 |
| (b) | off | `next:at(P,Location)` | `others:count` | rejects | 20 |
| (b) | off | `next:at(P,Location)` | `others:on_agent_cell` | rejects | 20 |
| (b) | off | `next:at(P,Location)` | `others:required` | rejects | 20 |
| (b) | off | `next:at(taxi,Location)` | `at(P,Location)` | n/a | 20 |
| (b) | off | `next:at(taxi,Location)` | `delivered(P)` | n/a | 20 |
| (b) | off | `next:at(taxi,Location)` | `dest(P,Location)` | n/a | 20 |
| (b) | off | `next:at(taxi,Location)` | `in(P,taxi)` | n/a | 20 |
| (b) | off | `next:at(taxi,Location)` | `others:count` | n/a | 20 |
| (b) | off | `next:at(taxi,Location)` | `others:on_agent_cell` | n/a | 20 |
| (b) | off | `next:at(taxi,Location)` | `others:required` | n/a | 20 |
| (b) | off | `next:in(P,taxi)` | `delivered(P)` | n/a | 20 |
| (b) | off | `next:in(P,taxi)` | `dest(P,Location)` | n/a | 20 |
| (b) | off | `next:in(P,taxi)` | `others:count` | n/a | 20 |
| (b) | off | `next:in(P,taxi)` | `others:on_agent_cell` | n/a | 20 |
| (b) | off | `next:in(P,taxi)` | `others:required` | n/a | 20 |
| (b) | off | `reward` | `delivered(P)` | n/a | 20 |
| (b) | off | `reward` | `dest(P,Location)` | n/a | 20 |
| (b) | off | `reward` | `others:count` | n/a | 20 |
| (b) | off | `reward` | `others:on_agent_cell` | n/a | 20 |
| (b) | off | `reward` | `others:required` | n/a | 20 |
| (b) | on | `done` | `delivered(P)` | n/a | 20 |
| (b) | on | `done` | `dest(P,Location)` | borderline | 2 |
| (b) | on | `done` | `dest(P,Location)` | does not reject | 15 |
| (b) | on | `done` | `dest(P,Location)` | rejects | 3 |
| (b) | on | `done` | `others:count` | rejects | 20 |
| (b) | on | `done` | `others:on_agent_cell` | rejects | 20 |
| (b) | on | `done` | `others:required` | rejects | 20 |
| (b) | on | `next:at(P,Location)` | `at(taxi,Location)` | rejects | 20 |
| (b) | on | `next:at(P,Location)` | `delivered(P)` | n/a | 20 |
| (b) | on | `next:at(P,Location)` | `dest(P,Location)` | rejects | 20 |
| (b) | on | `next:at(P,Location)` | `in(P,taxi)` | n/a | 20 |
| (b) | on | `next:at(P,Location)` | `others:count` | rejects | 20 |
| (b) | on | `next:at(P,Location)` | `others:on_agent_cell` | rejects | 20 |
| (b) | on | `next:at(P,Location)` | `others:required` | rejects | 20 |
| (b) | on | `next:at(taxi,Location)` | `at(P,Location)` | n/a | 20 |
| (b) | on | `next:at(taxi,Location)` | `delivered(P)` | n/a | 20 |
| (b) | on | `next:at(taxi,Location)` | `dest(P,Location)` | n/a | 20 |
| (b) | on | `next:at(taxi,Location)` | `in(P,taxi)` | n/a | 20 |
| (b) | on | `next:at(taxi,Location)` | `others:count` | n/a | 20 |
| (b) | on | `next:at(taxi,Location)` | `others:on_agent_cell` | n/a | 20 |
| (b) | on | `next:at(taxi,Location)` | `others:required` | n/a | 20 |
| (b) | on | `next:in(P,taxi)` | `delivered(P)` | n/a | 20 |
| (b) | on | `next:in(P,taxi)` | `dest(P,Location)` | n/a | 20 |
| (b) | on | `next:in(P,taxi)` | `others:count` | n/a | 20 |
| (b) | on | `next:in(P,taxi)` | `others:on_agent_cell` | n/a | 20 |
| (b) | on | `next:in(P,taxi)` | `others:required` | n/a | 20 |
| (b) | on | `reward` | `delivered(P)` | n/a | 20 |
| (b) | on | `reward` | `dest(P,Location)` | borderline | 1 |
| (b) | on | `reward` | `dest(P,Location)` | does not reject | 15 |
| (b) | on | `reward` | `dest(P,Location)` | rejects | 4 |
| (b) | on | `reward` | `others:count` | rejects | 20 |
| (b) | on | `reward` | `others:on_agent_cell` | rejects | 20 |
| (b) | on | `reward` | `others:required` | rejects | 20 |

- Prediction e1 FAILED: source (b), failure on, start H: others:on_agent_cell added by a direct blame, nothing else, no conflict left, final set = known answer, in every seed.
- Prediction e2 HELD: source (b), failure off, start H: nothing added.
- Prediction e3 HELD: source (b), start N2: nothing added.
- Prediction e4 FAILED: source (b), start positive control: at(P,Location) added, final set = known answer.
- Prediction e5 FAILED: source (a), cap 50: the same four statements.

