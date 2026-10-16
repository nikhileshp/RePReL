| view | precision | recall | extra (learned only) | missing (hand only) |
|---|---|---|---|---|
| edges | 0.29 | 0.50 | drop/R/at, drop/R/dest, drop/R/dropoff, drop/R/pickup, drop/at/at, drop/at/dest, drop/at/dropoff, drop/delivered/dropoff, drop/in/at, drop/in/dest, drop/in/dropoff, pickup/R/at, pickup/R/dropoff, pickup/R/pickup, pickup/at/at, pickup/at/pickup, pickup/in/pickup | drop/R/delivered, drop/delivered/delivered, drop/delivered/in, global/R/at, global/R/wall, pickup/R/in, pickup/in/in |
| closure | 0.71 | 0.91 | | |

| operator | extra literals | missing literals |
|---|---|---|
| drop | dropoff(), pickup() | in(P,taxi) |
| pickup | dropoff(), pickup() | - |
