## Part f. Table of all rows, failure off, POST HOC (source (b))

Git hash `3c25bb3`; `uv run python scripts/data_driven_e1b.py --part f`; wall time 162.2 s. Domain type: deterministic.


**Post hoc: the rule "drop the rows of calls that started with the precondition false" was decided after seeing E1's data.** Both tables are kept. V*-all = 4 cells.

| passengers | table | rows | cells of V*-all with two outcomes under H | of them with support two | cells with two outcomes outside V*-all under H (all seeds) | cells with two outcomes under the control N-out (all seeds) | runs with one under N-out |
|---|---|---|---|---|---|---|---|
| 2 | before (as in E1) | 421781 [420773, 422830] (419487-424190) | 4.00 [4.00, 4.00] (4.00-4.00) | 3.90 [3.70, 4.00] (3.00-4.00) | 0 | 0 | 0/10 |
| 2 | after (post hoc) | 421781 [420788, 422819] (419487-424190) | 4.00 [4.00, 4.00] (4.00-4.00) | 3.90 [3.70, 4.00] (3.00-4.00) | 0 | 0 | 0/10 |
| 3 | before (as in E1) | 463679 [459781, 467200] (453127-472333) | 4.00 [4.00, 4.00] (4.00-4.00) | 4.00 [4.00, 4.00] (4.00-4.00) | 7 | 31 | 10/10 |
| 3 | after (post hoc) | 460589 [457053, 463848] (450064-468815) | 4.00 [4.00, 4.00] (4.00-4.00) | 4.00 [4.00, 4.00] (4.00-4.00) | 0 | 0 | 0/10 |

| passengers | rows removed per run | calls removed per run | removed calls that are not part-d calls (all seeds) | part-d calls not removed (all seeds) |
|---|---|---|---|---|
| 2 | 0 [0, 0] (0-0) | 0.0 [0.0, 0.0] (0.0-0.0) | 0 | 0 |
| 3 | 3090 [2318, 3950] (941-5743) | 5.7 [4.3, 7.1] (1.0-10.0) | 0 | 0 |

- Prediction f HELD: after the removal, cells with two outcomes under N-out: 0; under H outside V*-all: 0; removed calls not in part d: 0; part-d calls not removed: 0.

