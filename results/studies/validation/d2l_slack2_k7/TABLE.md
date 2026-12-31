# D2L with slack, features up to size 7, more solver time

`run_d2l_slack_k7.sh`: up to 2 hours with 4 threads where the first run (`d2l_slack2`, up to 200 s with 1 thread, sizes to 8) had not
finished size 7. Rules for picks and tests are unchanged. Office is left out: it was scored by its old rules. "OPTIMUM": the solver proved
the cheapest feature set; "FEASIBLE": the best set found in the time, which may not be the cheapest.

| Operator | status | pool | features chosen | cost | lower bound | states left out | seconds | cost in the first run |
|---|---|---|---|---|---|---|---|---|
| goldminer reach | OPTIMUM | 363 | 3 | 16 | 16 | 0 | 3 | 16 (OPTIMUM) |
| goldminer mine | FEASIBLE | 1127 | 60 | 371 | 31 | 612 | 7201 | 371 (FEASIBLE) |
| goldminer get | FEASIBLE | 1087 | 9 | 45 | 35 | 0 | 7200 | 146 (FEASIBLE) |
| craftworld pick | OPTIMUM | 520 | 9 | 45 | 45 | 0 | 1089 | 115 (FEASIBLE) |
| craftworld go_to | OPTIMUM | 317 | 4 | 25 | 25 | 0 | 58 | 25 (OPTIMUM) |
| minigrid reach | OPTIMUM | 300 | 12 | 44 | 44 | 0 | 5327 | 150 (FEASIBLE) |
| minigrid unlock | OPTIMUM | 223 | 11 | 52 | 52 | 0 | 12 | 52 (OPTIMUM) |
| minigrid pickup | OPTIMUM | 240 | 15 | 77 | 77 | 0 | 10 | 77 (OPTIMUM) |
| dungeon attack_enemy | FEASIBLE | 2519 | 10 | 34 | 21 | 0 | 7202 | 62 (FEASIBLE) |
| dungeon get_key_in_door | OPTIMUM | 1503 | 7 | 24 | 24 | 0 | 3044 | 57 (FEASIBLE) |
| boxworld pick_key | OPTIMUM | 208 | 13 | 83 | 83 | 1022 | 132 | 83 (OPTIMUM) |
| boxworld unlock | OPTIMUM | 184 | 6 | 32 | 32 | 0 | 5 | 32 (OPTIMUM) |
| taxi pickup | OPTIMUM | 1406 | 2 | 14 | 14 | 0 | 58 | 14 (OPTIMUM) |
| taxi drop | OPTIMUM | 1370 | 2 | 14 | 14 | 0 | 92 | 14 (OPTIMUM) |

Whole task, zero-shot, on the earlier "new" maps (not the final fresh maps). First run -> this run:

| Domain | Test set | size limit alone, first (8) -> now (7) | validation pick, first -> now |
|---|---|---|---|
| craftworld | 10x10 / 12x12 / 14x14 | .13 / .48 / .37 -> .19 / .28 / .27 | .22 / .62 / .63 -> .33 / .39 / .43 |
| boxworld | three / four / ten | 0 / 0 / 0 -> .02 / 0 / 0 | .40 / 0 / .33 -> .40 / 0 / .33 |
| minigrid | 12 / 16 / 20 | 0 / 0 / 0 -> 0 / 0 / .00 | 0 / 0 / .01 -> 0 / 0 / .01 |
| goldminer | 8 / 10 / 12 | 0 -> 0 | 0 -> 0 |
| dungeon | large room / 3 enemies | 0 -> 0 | 0 -> 0 |
| taxi | six_walls_2p | 1 -> 1 | 1 -> 1 |
