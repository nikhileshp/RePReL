# Edges of each run against the simulator check

Sums over the runs and operators of a row; success as min / median / max. Rows marked superseded are the Switches runs with the action-lifting bug. Seeds 3002, 3005 and 3008 of Switches start from 2 candidates (flag).

| condition | setting | runs | added correct | added wrong | removed | removed needed | spurious left from the start | missing left | final success | flag |
|---|---|---|---|---|---|---|---|---|---|---|
| 1b | grabber | 10 | 76 | 0 | 0 | 0 | 76 | 0 | 1 / 1 / 1 |  |
| 1b | switches | 10 | 27 | 0 | 0 | 0 | 20 | 0 | 0.3 / 0.35 / 0.375 | 3 runs from 2 candidates |
| 1b | taxi_p1 | 10 | 96 | 0 | 0 | 0 | 69 | 0 | 0.95 / 1 / 1 |  |
| 1b | taxi_p2 | 10 | 96 | 0 | 0 | 0 | 69 | 0 | 0.8 / 0.9 / 1 |  |
| 1b | taxi_p3 | 10 | 96 | 0 | 0 | 0 | 69 | 0 | 0.55 / 0.775 / 1 |  |
| 1c | grabber | 10 | 76 | 0 | 0 | 0 | 76 | 0 | 1 / 1 / 1 |  |
| 1c | switches | 10 | 27 | 0 | 0 | 0 | 20 | 0 | 0.3 / 0.35 / 0.375 | 3 runs from 2 candidates |
| 1c | taxi_p1 | 10 | 96 | 0 | 0 | 0 | 69 | 0 | 0.95 / 1 / 1 |  |
| 1c | taxi_p2 | 10 | 96 | 0 | 0 | 0 | 69 | 0 | 0.8 / 0.9 / 1 |  |
| 1c | taxi_p3 | 10 | 97 | 1 | 0 | 0 | 69 | 0 | 0.55 / 0.775 / 1 |  |
| 1d | grabber | 10 | 77 | 0 | 33 | 0 | 56 | 0 | 1 / 1 / 1 |  |
| 1d | switches | 10 | 27 | 0 | 20 | 0 | 0 | 0 | 0.3 / 0.35 / 0.375 | 3 runs from 2 candidates |
| 1d | taxi_p1 | 10 | 100 | 0 | 28 | 0 | 42 | 0 | 0.95 / 1 / 1 |  |
| 1d | taxi_p2 | 10 | 100 | 0 | 20 | 0 | 46 | 0 | 0.8 / 0.9 / 1 |  |
| 1d | taxi_p3 | 10 | 100 | 0 | 20 | 0 | 46 | 0 | 0.55 / 0.775 / 1 |  |
| 1b | switches | 10 | 27 | 0 | 0 | 0 | 20 | 0 | 0 / 0 / 0 | action-lifting bug, superseded; 3 runs from 2 candidates |
| 1d | switches | 10 | 27 | 0 | 20 | 0 | 0 | 0 | 0 / 0 / 0 | action-lifting bug, superseded; 3 runs from 2 candidates |

## Removed edges that the simulator check calls needed

None.
