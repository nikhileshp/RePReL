| view | precision | recall | extra (learned only) | missing (hand only) |
|---|---|---|---|---|
| edges | 0.81 | 0.54 | drop/at/in, drop/delivered/in, drop/in/in | drop/R/at, drop/R/dest, drop/R/dropoff, drop/R/pickup, global/R/move, global/at/at, global/at/move, global/at/wall, pickup/R/at, pickup/R/dropoff, pickup/R/pickup |
| closure | 0.62 | 0.36 | | |

| operator | extra literals | missing literals |
|---|---|---|
| drop | at(V0,V1), in(P,V0) | at(taxi,V0), move(V0), pickup(), wall(V0,V1) |
| pickup | at(V0,V1) | at(P,V0), at(taxi,V0), dropoff(), move(V0), wall(V0,V1) |
