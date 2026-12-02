## Part d. `pickup(P)` called for a passenger that is already delivered (source (b))

Git hash `3c25bb3`; `uv run python scripts/data_driven_e1b.py --part d`; wall time 13.2 s. Domain type: deterministic.


A call = consecutive steps of one operator instance inside one episode. Source (a): 0 by construction (a row exists only where the precondition holds).

| passengers | failure | calls of `pickup` | calls with P delivered at the start | runs with such a call | rows of those calls | share of all `pickup` rows (%) | longest such call (rows) | such calls in third 1 / 2 / 3 (mean) | calls starting outside the scope with P not delivered (all seeds) | calls with P delivered that start in scope (all seeds) |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | on | 41878 [41815, 41943] (41698-42038) | 0.0 [0.0, 0.0] (0.0-0.0) | 0/10 | 0 [0, 0] (0-0) | 0.00 [0.00, 0.00] (0.00-0.00) | 0 | 0.0 / 0.0 / 0.0 | 0 | 0 |
| 2 | off | 41565 [41507, 41625] (41406-41712) | 0.0 [0.0, 0.0] (0.0-0.0) | 0/10 | 0 [0, 0] (0-0) | 0.00 [0.00, 0.00] (0.00-0.00) | 0 | 0.0 / 0.0 / 0.0 | 0 | 0 |
| 3 | on | 40309 [40240, 40373] (40089-40487) | 0.0 [0.0, 0.0] (0.0-0.0) | 0/10 | 0 [0, 0] (0-0) | 0.00 [0.00, 0.00] (0.00-0.00) | 0 | 0.0 / 0.0 / 0.0 | 0 | 0 |
| 3 | off | 36628 [36377, 36916] (36134-37482) | 5.7 [4.3, 7.1] (1.0-10.0) | 10/10 | 3090 [2318, 3950] (941-5743) | 0.66 [0.49, 0.85] (0.21-1.23) | 950 | 5.4 / 0.2 / 0.1 | 0 | 0 |

- Prediction d HELD: runs with a call of pickup(P) for a delivered P: 2 passengers, failure on: 0/10; 2 passengers, failure off: 0/10; 3 passengers, failure on: 0/10; 3 passengers, failure off: 10/10.

