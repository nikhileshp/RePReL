# E0c: verdicts that differ from E0b, by target

Git hash `c908ea9`; `uv run python scripts/classify_data_driven_e0c.py --reference <old-rule rerun>`.
Existing records only; nothing was run. A count is a (check, rule variant, target) with that difference.

| domain | operator | target class | checks with a difference there | what differs | class | count | first example |
|---|---|---|---|---|---|---|---|
| grabber_distinct | put | own | 170 | coverage of the column | column constant | 828 | e0, done, failure False, n 100, seed 0, removed at(hand,Pos) |
| grabber_distinct | put | own | 170 | exact blames | column constant | 192 | e0, done, failure False, n 1000, seed 0, removed at(hand,Pos) |
| grabber_shared | get | own | 1 | columns added by the loop | other | 2 | e0b, done, failure True, n 100, seed 7, removed others:on_agent_cell |
| grabber_shared | get | summary | 496 | columns added by the loop | n/a | 333 | e0b, next:others:on_agent_cell, failure False, n 100, seed 0, removed at(X,Pos) |
| grabber_shared | get | summary | 496 | coverage of another column | n/a | 432 | e0, next:others:on_agent_cell, failure False, n 100, seed 1, removed at(hand,Pos) |
| grabber_shared | get | summary | 496 | exact blames | n/a | 452 | e0, next:others:on_agent_cell, failure False, n 100, seed 0, added others:required |
| grabber_shared | get | summary | 496 | rule | n/a | 90 | e0b, next:others:on_agent_cell, failure False, n 100, seed 0, added others:required |
| grabber_shared | get | summary | 496 | unexplained profiles | n/a | 960 | e0, next:others:on_agent_cell, failure False, n 100, seed 0, added others:required |
| grabber_shared | put | own | 176 | coverage of the column | column constant | 856 | e0, done, failure False, n 100, seed 0, removed at(hand,Pos) |
| grabber_shared | put | own | 176 | exact blames | column constant | 208 | e0, done, failure False, n 100, seed 3, removed at(hand,Pos) |

Status of a column is not per target and is not in this table (see `tables.md`, Table 2).

- grabber_distinct `get`: 0 checks differ on an own target, 0 on a summary target.
- grabber_distinct `put`: 170 checks differ on an own target, 0 on a summary target.
- grabber_shared `get`: 1 checks differ on an own target, 496 on a summary target.
- grabber_shared `put`: 176 checks differ on an own target, 0 on a summary target.

Own-target differences in class `other`: 2.
