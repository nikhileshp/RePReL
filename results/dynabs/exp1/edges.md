# Edges of each run against the simulator check

Sums over the runs and operators of a row; success as min / median / max. Rows marked superseded are the Switches runs with the action-lifting bug. Seeds 3002, 3005 and 3008 of Switches start from 2 candidates (flag).

| condition | setting | runs | added correct | added wrong | removed | removed needed | spurious left from the start | missing left | final success | flag |
|---|---|---|---|---|---|---|---|---|---|---|
| 1g | grabber | 10 | 100 | 0 | 0 | 0 | 0 | 0 | 1 / 1 / 1 |  |
| 1g | switches | 10 | 30 | 0 | 0 | 0 | 0 | 0 | 0.3 / 0.35 / 0.375 |  |
| 1g | taxi_p1 | 10 | 130 | 0 | 0 | 0 | 0 | 0 | 0.95 / 1 / 1 |  |
| 1g | taxi_p2 | 10 | 130 | 0 | 0 | 0 | 0 | 0 | 0.8 / 0.9 / 1 |  |
| 1g | taxi_p3 | 10 | 130 | 0 | 0 | 0 | 0 | 0 | 0.55 / 0.775 / 1 |  |

## Removed edges that the simulator check calls needed

None.
