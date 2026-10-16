| view | precision | recall | extra (learned only) | missing (hand only) |
|---|---|---|---|---|
| edges | 0.25 | 0.29 | drop/at/at, drop/at/dest, drop/at/dropoff, drop/at/in, drop/delivered/dropoff, drop/in/at, drop/in/dest, drop/in/dropoff, drop/in/in, pickup/at/at, pickup/at/pickup, pickup/in/pickup | drop/R/delivered, drop/delivered/delivered, global/R/at, global/R/move, global/R/wall, global/at/at, global/at/move, global/at/wall, pickup/R/in, pickup/in/in |
| closure | 0.38 | 0.27 | | |

| operator | extra literals | missing literals |
|---|---|---|
| drop | at(V0,V1), dropoff(), in(P,V0) | at(taxi,V0), in(P,taxi), move(V0), wall(V0,V1) |
| pickup | at(V0,V1), pickup() | at(P,V0), at(taxi,V0), move(V0), wall(V0,V1) |
