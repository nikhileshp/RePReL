| view | precision | recall | extra (learned only) | missing (hand only) |
|---|---|---|---|---|
| edges | 0.26 | 0.64 | drop/R/at, drop/R/dest, drop/R/dropoff, drop/R/pickup, drop/at/at, drop/at/dest, drop/at/dropoff, drop/delivered/dropoff, drop/in/at, drop/in/dest, drop/in/dropoff, pickup/R/at, pickup/R/dest, pickup/R/dropoff, pickup/R/pickup, pickup/at/at, pickup/at/dest, pickup/at/dropoff, pickup/at/in, pickup/at/pickup, pickup/delivered/at, pickup/delivered/dropoff, pickup/delivered/in, pickup/in/dest, pickup/in/dropoff, pickup/in/pickup | drop/R/delivered, drop/delivered/delivered, drop/delivered/in, global/R/at, global/R/wall |
| closure | 0.50 | 0.91 | | |

| operator | extra literals | missing literals |
|---|---|---|
| drop | dropoff(), pickup() | in(P,taxi) |
| pickup | at(V0,V1), dest(P,V0), dest(V0,V1), dropoff(), in(V0,taxi), not at(taxi,V0), not dest(V0,V1), pickup() | - |
