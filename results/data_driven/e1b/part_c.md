## Part c. Does the best action change inside a cell? (exact solver; an answer key, it sets state)

Git hash `3c25bb3`; `uv run python scripts/data_driven_e1b.py --part c --workers 10`; wall time 41.0 s. Domain type: deterministic.


Value iteration of `reprel.verification.ground.solve_subtask`, discount 0.99, intrinsic reward -0.1 per step, terminal reward 11. A best action is within 1e-06 of the best value. `pickup` is the conflicting action of every cell.

| passengers | failure | instance | states solved | of them in scope | seconds |
|---|---|---|---|---|---|
| 2 | on | pickup(p1) | 8,580 | 8,580 | 2.4 |
| 2 | on | pickup(p2) | 8,580 | 8,580 | 2.5 |
| 2 | off | pickup(p1) | 11,220 | 8,580 | 2.5 |
| 2 | off | pickup(p2) | 11,220 | 8,580 | 2.5 |
| 3 | on | pickup(p1) | 93,720 | 93,720 | 32.3 |
| 3 | on | pickup(p2) | 93,720 | 93,720 | 32.4 |
| 3 | on | pickup(p3) | 93,720 | 93,720 | 32.5 |
| 3 | off | pickup(p1) | 162,360 | 93,720 | 39.6 |
| 3 | off | pickup(p2) | 162,360 | 93,720 | 40.0 |
| 3 | off | pickup(p3) | 162,360 | 93,720 | 39.9 |

### The 12 V* cells: in-scope ground states merged by the cell, over the instances

| passengers | failure | cell | merged states | same set of best actions | sets of best actions (states) | states where `pickup` is a best action | loss of `pickup` against the best action | smallest gap, best to next-best action | one action for the whole cell: its largest loss |
|---|---|---|---|---|---|---|---|---|---|
| 2 | on | taxi l_0_0, P l_0_7, pickup | 78 | yes | {south, east}: 78 | 0/78 | 0.1834 to 19.4402 | 0.1834 | east: 0.0000 |
| 2 | on | taxi l_0_0, P l_7_0, pickup | 78 | yes | {south}: 78 | 0/78 | 0.1948 to 20.5802 | 0.1948 | south: 0.0000 |
| 2 | on | taxi l_0_0, P l_7_5, pickup | 78 | yes | {south, east}: 78 | 0/78 | 0.1853 to 19.6254 | 0.1853 | east: 0.0000 |
| 2 | on | taxi l_0_7, P l_0_0, pickup | 78 | yes | {south, west}: 78 | 0/78 | 0.1834 to 19.4402 | 0.1834 | south: 0.0000 |
| 2 | on | taxi l_0_7, P l_7_0, pickup | 78 | yes | {south, west}: 78 | 0/78 | 0.1816 to 19.2568 | 0.1816 | south: 0.0000 |
| 2 | on | taxi l_0_7, P l_7_5, pickup | 78 | yes | {south, west}: 78 | 0/78 | 0.1909 to 20.1925 | 0.1909 | south: 0.0000 |
| 2 | on | taxi l_7_0, P l_0_0, pickup | 78 | yes | {north}: 78 | 0/78 | 0.1948 to 20.5802 | 0.1948 | north: 0.0000 |
| 2 | on | taxi l_7_0, P l_0_7, pickup | 78 | yes | {north}: 78 | 0/78 | 0.1816 to 19.2568 | 0.1816 | north: 0.0000 |
| 2 | on | taxi l_7_0, P l_7_5, pickup | 78 | yes | {north}: 78 | 0/78 | 0.1871 to 19.8126 | 0.1871 | north: 0.0000 |
| 2 | on | taxi l_7_5, P l_0_0, pickup | 78 | yes | {north}: 78 | 0/78 | 0.1853 to 19.6254 | 0.1853 | north: 0.0000 |
| 2 | on | taxi l_7_5, P l_0_7, pickup | 78 | yes | {north, east}: 78 | 0/78 | 0.1909 to 20.1925 | 0.1909 | east: 0.0000 |
| 2 | on | taxi l_7_5, P l_7_0, pickup | 78 | yes | {north}: 78 | 0/78 | 0.1871 to 19.8126 | 0.1871 | north: 0.0000 |
| 2 | off | taxi l_0_0, P l_0_7, pickup | 78 | yes | {south, east}: 78 | 0/78 | 0.1834 to 1.7537 | 0.1834 | east: 0.0000 |
| 2 | off | taxi l_0_0, P l_7_0, pickup | 78 | yes | {south}: 78 | 0/78 | 0.1948 to 3.8643 | 0.1948 | south: 0.0000 |
| 2 | off | taxi l_0_0, P l_7_5, pickup | 78 | yes | {south, east}: 78 | 0/78 | 0.1853 to 2.1048 | 0.1853 | east: 0.0000 |
| 2 | off | taxi l_0_7, P l_0_0, pickup | 78 | yes | {south, west}: 78 | 0/78 | 0.1834 to 1.7537 | 0.1834 | south: 0.0000 |
| 2 | off | taxi l_0_7, P l_7_0, pickup | 78 | yes | {south, west}: 78 | 0/78 | 0.1816 to 1.4027 | 0.1816 | south: 0.0000 |
| 2 | off | taxi l_0_7, P l_7_5, pickup | 78 | yes | {south, west}: 78 | 0/78 | 0.1909 to 3.1595 | 0.1909 | south: 0.0000 |
| 2 | off | taxi l_7_0, P l_0_0, pickup | 78 | yes | {north}: 78 | 0/78 | 0.1948 to 3.8643 | 0.1948 | north: 0.0000 |
| 2 | off | taxi l_7_0, P l_0_7, pickup | 78 | yes | {north}: 78 | 0/78 | 0.1816 to 1.4027 | 0.1816 | north: 0.0000 |
| 2 | off | taxi l_7_0, P l_7_5, pickup | 78 | yes | {north}: 78 | 0/78 | 0.1871 to 2.4561 | 0.1871 | north: 0.0000 |
| 2 | off | taxi l_7_5, P l_0_0, pickup | 78 | yes | {north}: 78 | 0/78 | 0.1853 to 2.1048 | 0.1853 | north: 0.0000 |
| 2 | off | taxi l_7_5, P l_0_7, pickup | 78 | yes | {north, east}: 78 | 0/78 | 0.1909 to 3.1595 | 0.1909 | east: 0.0000 |
| 2 | off | taxi l_7_5, P l_7_0, pickup | 78 | yes | {north}: 78 | 0/78 | 0.1871 to 2.4561 | 0.1871 | north: 0.0000 |
| 3 | on | taxi l_0_0, P l_0_7, pickup | 1278 | yes | {south, east}: 1278 | 0/1278 | 0.1834 to 19.4402 | 0.1834 | east: 0.0000 |
| 3 | on | taxi l_0_0, P l_7_0, pickup | 1278 | yes | {south}: 1278 | 0/1278 | 0.1948 to 20.5802 | 0.1948 | south: 0.0000 |
| 3 | on | taxi l_0_0, P l_7_5, pickup | 1278 | yes | {south, east}: 1278 | 0/1278 | 0.1853 to 19.6254 | 0.1853 | east: 0.0000 |
| 3 | on | taxi l_0_7, P l_0_0, pickup | 1278 | yes | {south, west}: 1278 | 0/1278 | 0.1834 to 19.4402 | 0.1834 | south: 0.0000 |
| 3 | on | taxi l_0_7, P l_7_0, pickup | 1278 | yes | {south, west}: 1278 | 0/1278 | 0.1816 to 19.2568 | 0.1816 | south: 0.0000 |
| 3 | on | taxi l_0_7, P l_7_5, pickup | 1278 | yes | {south, west}: 1278 | 0/1278 | 0.1909 to 20.1925 | 0.1909 | south: 0.0000 |
| 3 | on | taxi l_7_0, P l_0_0, pickup | 1278 | yes | {north}: 1278 | 0/1278 | 0.1948 to 20.5802 | 0.1948 | north: 0.0000 |
| 3 | on | taxi l_7_0, P l_0_7, pickup | 1278 | yes | {north}: 1278 | 0/1278 | 0.1816 to 19.2568 | 0.1816 | north: 0.0000 |
| 3 | on | taxi l_7_0, P l_7_5, pickup | 1278 | yes | {north}: 1278 | 0/1278 | 0.1871 to 19.8126 | 0.1871 | north: 0.0000 |
| 3 | on | taxi l_7_5, P l_0_0, pickup | 1278 | yes | {north}: 1278 | 0/1278 | 0.1853 to 19.6254 | 0.1853 | north: 0.0000 |
| 3 | on | taxi l_7_5, P l_0_7, pickup | 1278 | yes | {north, east}: 1278 | 0/1278 | 0.1909 to 20.1925 | 0.1909 | east: 0.0000 |
| 3 | on | taxi l_7_5, P l_7_0, pickup | 1278 | yes | {north}: 1278 | 0/1278 | 0.1871 to 19.8126 | 0.1871 | north: 0.0000 |
| 3 | off | taxi l_0_0, P l_0_7, pickup | 1278 | yes | {south, east}: 1278 | 0/1278 | 0.1834 to 1.7537 | 0.1834 | east: 0.0000 |
| 3 | off | taxi l_0_0, P l_7_0, pickup | 1278 | yes | {south}: 1278 | 0/1278 | 0.1948 to 3.8643 | 0.1948 | south: 0.0000 |
| 3 | off | taxi l_0_0, P l_7_5, pickup | 1278 | yes | {south, east}: 1278 | 0/1278 | 0.1853 to 2.1048 | 0.1853 | east: 0.0000 |
| 3 | off | taxi l_0_7, P l_0_0, pickup | 1278 | yes | {south, west}: 1278 | 0/1278 | 0.1834 to 1.7537 | 0.1834 | south: 0.0000 |
| 3 | off | taxi l_0_7, P l_7_0, pickup | 1278 | yes | {south, west}: 1278 | 0/1278 | 0.1816 to 1.4027 | 0.1816 | south: 0.0000 |
| 3 | off | taxi l_0_7, P l_7_5, pickup | 1278 | yes | {south, west}: 1278 | 0/1278 | 0.1909 to 3.1595 | 0.1909 | south: 0.0000 |
| 3 | off | taxi l_7_0, P l_0_0, pickup | 1278 | yes | {north}: 1278 | 0/1278 | 0.1948 to 3.8643 | 0.1948 | north: 0.0000 |
| 3 | off | taxi l_7_0, P l_0_7, pickup | 1278 | yes | {north}: 1278 | 0/1278 | 0.1816 to 1.4027 | 0.1816 | north: 0.0000 |
| 3 | off | taxi l_7_0, P l_7_5, pickup | 1278 | yes | {north}: 1278 | 0/1278 | 0.1871 to 2.4561 | 0.1871 | north: 0.0000 |
| 3 | off | taxi l_7_5, P l_0_0, pickup | 1278 | yes | {north}: 1278 | 0/1278 | 0.1853 to 2.1048 | 0.1853 | north: 0.0000 |
| 3 | off | taxi l_7_5, P l_0_7, pickup | 1278 | yes | {north, east}: 1278 | 0/1278 | 0.1909 to 3.1595 | 0.1909 | east: 0.0000 |
| 3 | off | taxi l_7_5, P l_7_0, pickup | 1278 | yes | {north}: 1278 | 0/1278 | 0.1871 to 2.4561 | 0.1871 | north: 0.0000 |

### The 4 cells of V*-all, failure off: every reachable ground state merged by the cell

| passengers | failure | cell | merged states | same set of best actions | sets of best actions (states) | states where `pickup` is a best action | loss of `pickup` against the best action | smallest gap, best to next-best action | one action for the whole cell: its largest loss |
|---|---|---|---|---|---|---|---|---|---|
| 2 | off | taxi l_0_0, P l_0_0, pickup | 102 | no | {dropoff}: 6; {pickup}: 78; {south}: 6; {south, east}: 12 | 78/102 | 0.0000 to 0.2069 | 0.1593 | pickup: 0.2069 |
| 2 | off | taxi l_0_7, P l_0_7, pickup | 102 | no | {dropoff}: 6; {pickup}: 78; {south, west}: 18 | 78/102 | 0.0000 to 0.2069 | 0.1562 | pickup: 0.2069 |
| 2 | off | taxi l_7_0, P l_7_0, pickup | 102 | no | {dropoff}: 6; {north}: 18; {pickup}: 78 | 78/102 | 0.0000 to 0.2069 | 0.1562 | pickup: 0.2069 |
| 2 | off | taxi l_7_5, P l_7_5, pickup | 102 | no | {dropoff}: 6; {north}: 12; {north, east}: 6; {pickup}: 78 | 78/102 | 0.0000 to 0.2069 | 0.1626 | pickup: 0.2069 |
| 3 | off | taxi l_0_0, P l_0_0, pickup | 2214 | no | {dropoff}: 234; {pickup}: 1278; {south}: 234; {south, east}: 468 | 1278/2214 | 0.0000 to 0.2069 | 0.1593 | pickup: 0.2069 |
| 3 | off | taxi l_0_7, P l_0_7, pickup | 2214 | no | {dropoff}: 234; {pickup}: 1278; {south, west}: 702 | 1278/2214 | 0.0000 to 0.2069 | 0.1562 | pickup: 0.2069 |
| 3 | off | taxi l_7_0, P l_7_0, pickup | 2214 | no | {dropoff}: 234; {north}: 702; {pickup}: 1278 | 1278/2214 | 0.0000 to 0.2069 | 0.1562 | pickup: 0.2069 |
| 3 | off | taxi l_7_5, P l_7_5, pickup | 2214 | no | {dropoff}: 234; {north}: 468; {north, east}: 234; {pickup}: 1278 | 1278/2214 | 0.0000 to 0.2069 | 0.1626 | pickup: 0.2069 |

- Prediction c1 HELD: same set of best actions in every cell: yes; `pickup` a best action in some merged state: no (passengers [2, 3]).
- Prediction c2 HELD: the set of best actions differs in every cell of V*-all: yes; `pickup` is a best action exactly where nobody rides: yes.

