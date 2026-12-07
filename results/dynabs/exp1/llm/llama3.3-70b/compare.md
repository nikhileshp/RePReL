# 1b and 1d against 1g (empty start)

1b and 1d start from the LLM's DBNs (best of up to three), 1g from a DBN without edges; otherwise the same settings, seeds and evaluation interval. Success as min / median / max over the seeds. ⚑: includes Switches seeds 3002, 3005, 3008, which start from 2 candidates in 1b and 1d.

## 1. Per setting

| setting | condition | runs | edges added | added wrong | removed | removed needed | spurious at end | spurious left from the start | missing at end | rounds | final success | runs whose kept set differs from 1b's |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| grabber | 1b | 10 | 76 | 0 | 0 | 0 | 76 | 76 | 0 | [2] | 1 / 1 / 1 | - |
| grabber | 1c | 10 | 76 | 0 | 0 | 0 | 76 | 76 | 0 | [2] | 1 / 1 / 1 | 0 |
| grabber | 1d | 10 | 77 | 0 | 33 | 0 | 56 | 56 | 0 | [2] | 1 / 1 / 1 | 6 |
| grabber | 1g | 10 | 100 | 0 | 0 | 0 | 0 | 0 | 0 | [2] | 1 / 1 / 1 | 6 |
| switches | 1b ⚑ | 10 | 27 | 0 | 0 | 0 | 20 | 20 | 0 | [2] | 0.3 / 0.35 / 0.375 | - |
| switches | 1c ⚑ | 10 | 27 | 0 | 0 | 0 | 20 | 20 | 0 | [2] | 0.3 / 0.35 / 0.375 | 0 |
| switches | 1d ⚑ | 10 | 27 | 0 | 20 | 0 | 0 | 0 | 0 | [2] | 0.3 / 0.35 / 0.375 | 10 |
| switches | 1g | 10 | 30 | 0 | 0 | 0 | 0 | 0 | 0 | [2] | 0.3 / 0.35 / 0.375 | 10 |
| taxi_p1 | 1b | 10 | 96 | 0 | 0 | 0 | 69 | 69 | 0 | [2] | 0.95 / 1 / 1 | - |
| taxi_p1 | 1c | 10 | 96 | 0 | 0 | 0 | 69 | 69 | 0 | [2] | 0.95 / 1 / 1 | 0 |
| taxi_p1 | 1d | 10 | 100 | 0 | 28 | 0 | 42 | 42 | 0 | [2] | 0.95 / 1 / 1 | 3 |
| taxi_p1 | 1g | 10 | 130 | 0 | 0 | 0 | 0 | 0 | 0 | [2] | 0.95 / 1 / 1 | 3 |
| taxi_p2 | 1b | 10 | 96 | 0 | 0 | 0 | 69 | 69 | 0 | [2] | 0.8 / 0.9 / 1 | - |
| taxi_p2 | 1c | 10 | 96 | 0 | 0 | 0 | 69 | 69 | 0 | [2] | 0.8 / 0.9 / 1 | 0 |
| taxi_p2 | 1d | 10 | 100 | 0 | 20 | 0 | 46 | 46 | 0 | [2] | 0.8 / 0.9 / 1 | 3 |
| taxi_p2 | 1g | 10 | 130 | 0 | 0 | 0 | 0 | 0 | 0 | [2] | 0.8 / 0.9 / 1 | 3 |
| taxi_p3 | 1b | 10 | 96 | 0 | 0 | 0 | 69 | 69 | 0 | [2, 3] | 0.55 / 0.775 / 1 | - |
| taxi_p3 | 1c | 10 | 98 | 1 | 0 | 0 | 69 | 69 | 0 | [2, 3] | 0.55 / 0.775 / 1 | 0 |
| taxi_p3 | 1d | 10 | 100 | 0 | 20 | 0 | 46 | 46 | 0 | [2, 3] | 0.55 / 0.775 / 1 | 3 |
| taxi_p3 | 1g | 10 | 130 | 0 | 0 | 0 | 0 | 0 | 0 | [2, 3] | 0.55 / 0.775 / 1 | 3 |

## 2. Success before (1b) and after removal (1d), same seed

| setting | seeds | equal | higher in 1d | lower in 1d | mean 1b | mean 1d |
|---|---|---|---|---|---|---|
| grabber | 10 | 10 | 0 | 0 | 1.000 | 1.000 |
| switches | 10 | 10 | 0 | 0 | 0.341 | 0.341 |
| taxi_p1 | 10 | 10 | 0 | 0 | 0.995 | 0.995 |
| taxi_p2 | 10 | 10 | 0 | 0 | 0.900 | 0.900 |
| taxi_p3 | 10 | 10 | 0 | 0 | 0.780 | 0.780 |

Removed edges that the simulator check calls needed: none.

## 3. Per run

| setting | seed | condition | edges added | removed | rounds | missing at end | spurious at end | final success | kept at the end |
|---|---|---|---|---|---|---|---|---|---|
| grabber | 3000 | 1b | 7 | 0 | 2 | 0 | 7 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3000 | 1c | 7 | 0 | 2 | 0 | 7 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3000 | 1d | 8 | 3 | 2 | 0 | 5 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3000 | 1g | 10 | 0 | 2 | 0 | 0 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3001 | 1b | 8 | 0 | 2 | 0 | 9 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos), held(X), stored(X) |
| grabber | 3001 | 1c | 8 | 0 | 2 | 0 | 9 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos), held(X), stored(X) |
| grabber | 3001 | 1d | 7 | 4 | 2 | 0 | 7 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3001 | 1g | 10 | 0 | 2 | 0 | 0 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3002 | 1b | 8 | 0 | 2 | 0 | 7 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos), held(X), stored(X) |
| grabber | 3002 | 1c | 8 | 0 | 2 | 0 | 7 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos), held(X), stored(X) |
| grabber | 3002 | 1d | 8 | 3 | 2 | 0 | 5 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3002 | 1g | 10 | 0 | 2 | 0 | 0 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3003 | 1b | 7 | 0 | 2 | 0 | 7 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3003 | 1c | 7 | 0 | 2 | 0 | 7 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3003 | 1d | 8 | 3 | 2 | 0 | 5 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3003 | 1g | 10 | 0 | 2 | 0 | 0 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3004 | 1b | 8 | 0 | 2 | 0 | 9 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos), held(X), stored(X) |
| grabber | 3004 | 1c | 8 | 0 | 2 | 0 | 9 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos), held(X), stored(X) |
| grabber | 3004 | 1d | 7 | 4 | 2 | 0 | 7 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3004 | 1g | 10 | 0 | 2 | 0 | 0 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3005 | 1b | 8 | 0 | 2 | 0 | 7 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos), held(X), stored(X) |
| grabber | 3005 | 1c | 8 | 0 | 2 | 0 | 7 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos), held(X), stored(X) |
| grabber | 3005 | 1d | 8 | 3 | 2 | 0 | 5 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3005 | 1g | 10 | 0 | 2 | 0 | 0 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3006 | 1b | 7 | 0 | 2 | 0 | 7 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3006 | 1c | 7 | 0 | 2 | 0 | 7 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3006 | 1d | 8 | 3 | 2 | 0 | 5 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3006 | 1g | 10 | 0 | 2 | 0 | 0 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3007 | 1b | 8 | 0 | 2 | 0 | 9 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos), held(X), stored(X) |
| grabber | 3007 | 1c | 8 | 0 | 2 | 0 | 9 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos), held(X), stored(X) |
| grabber | 3007 | 1d | 7 | 4 | 2 | 0 | 7 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3007 | 1g | 10 | 0 | 2 | 0 | 0 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3008 | 1b | 8 | 0 | 2 | 0 | 7 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos), held(X), stored(X) |
| grabber | 3008 | 1c | 8 | 0 | 2 | 0 | 7 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos), held(X), stored(X) |
| grabber | 3008 | 1d | 8 | 3 | 2 | 0 | 5 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3008 | 1g | 10 | 0 | 2 | 0 | 0 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3009 | 1b | 7 | 0 | 2 | 0 | 7 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3009 | 1c | 7 | 0 | 2 | 0 | 7 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3009 | 1d | 8 | 3 | 2 | 0 | 5 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| grabber | 3009 | 1g | 10 | 0 | 2 | 0 | 0 | 1.0 | get: at(X,Pos), at(hand,Pos); put: at(hand,Pos) |
| switches | 3000 | 1b | 3 | 0 | 2 | 0 | 2 | 0.345 | turn_on: locked(S), on(S) |
| switches | 3000 | 1c | 3 | 0 | 2 | 0 | 2 | 0.345 | turn_on: locked(S), on(S) |
| switches | 3000 | 1d | 3 | 2 | 2 | 0 | 0 | 0.345 | turn_on: locked(S) |
| switches | 3000 | 1g | 3 | 0 | 2 | 0 | 0 | 0.345 | turn_on: locked(S) |
| switches | 3001 | 1b | 3 | 0 | 2 | 0 | 2 | 0.325 | turn_on: locked(S), on(S) |
| switches | 3001 | 1c | 3 | 0 | 2 | 0 | 2 | 0.325 | turn_on: locked(S), on(S) |
| switches | 3001 | 1d | 3 | 2 | 2 | 0 | 0 | 0.325 | turn_on: locked(S) |
| switches | 3001 | 1g | 3 | 0 | 2 | 0 | 0 | 0.325 | turn_on: locked(S) |
| switches | 3002 | 1b ⚑ | 2 | 0 | 2 | 0 | 2 | 0.3 | turn_on: locked(S), on(S) |
| switches | 3002 | 1c ⚑ | 2 | 0 | 2 | 0 | 2 | 0.3 | turn_on: locked(S), on(S) |
| switches | 3002 | 1d ⚑ | 2 | 2 | 2 | 0 | 0 | 0.3 | turn_on: locked(S) |
| switches | 3002 | 1g | 3 | 0 | 2 | 0 | 0 | 0.3 | turn_on: locked(S) |
| switches | 3003 | 1b | 3 | 0 | 2 | 0 | 2 | 0.32 | turn_on: locked(S), on(S) |
| switches | 3003 | 1c | 3 | 0 | 2 | 0 | 2 | 0.32 | turn_on: locked(S), on(S) |
| switches | 3003 | 1d | 3 | 2 | 2 | 0 | 0 | 0.32 | turn_on: locked(S) |
| switches | 3003 | 1g | 3 | 0 | 2 | 0 | 0 | 0.32 | turn_on: locked(S) |
| switches | 3004 | 1b | 3 | 0 | 2 | 0 | 2 | 0.365 | turn_on: locked(S), on(S) |
| switches | 3004 | 1c | 3 | 0 | 2 | 0 | 2 | 0.365 | turn_on: locked(S), on(S) |
| switches | 3004 | 1d | 3 | 2 | 2 | 0 | 0 | 0.365 | turn_on: locked(S) |
| switches | 3004 | 1g | 3 | 0 | 2 | 0 | 0 | 0.365 | turn_on: locked(S) |
| switches | 3005 | 1b ⚑ | 2 | 0 | 2 | 0 | 2 | 0.3 | turn_on: locked(S), on(S) |
| switches | 3005 | 1c ⚑ | 2 | 0 | 2 | 0 | 2 | 0.3 | turn_on: locked(S), on(S) |
| switches | 3005 | 1d ⚑ | 2 | 2 | 2 | 0 | 0 | 0.3 | turn_on: locked(S) |
| switches | 3005 | 1g | 3 | 0 | 2 | 0 | 0 | 0.3 | turn_on: locked(S) |
| switches | 3006 | 1b | 3 | 0 | 2 | 0 | 2 | 0.375 | turn_on: locked(S), on(S) |
| switches | 3006 | 1c | 3 | 0 | 2 | 0 | 2 | 0.375 | turn_on: locked(S), on(S) |
| switches | 3006 | 1d | 3 | 2 | 2 | 0 | 0 | 0.375 | turn_on: locked(S) |
| switches | 3006 | 1g | 3 | 0 | 2 | 0 | 0 | 0.375 | turn_on: locked(S) |
| switches | 3007 | 1b | 3 | 0 | 2 | 0 | 2 | 0.355 | turn_on: locked(S), on(S) |
| switches | 3007 | 1c | 3 | 0 | 2 | 0 | 2 | 0.355 | turn_on: locked(S), on(S) |
| switches | 3007 | 1d | 3 | 2 | 2 | 0 | 0 | 0.355 | turn_on: locked(S) |
| switches | 3007 | 1g | 3 | 0 | 2 | 0 | 0 | 0.355 | turn_on: locked(S) |
| switches | 3008 | 1b ⚑ | 2 | 0 | 2 | 0 | 2 | 0.355 | turn_on: locked(S), on(S) |
| switches | 3008 | 1c ⚑ | 2 | 0 | 2 | 0 | 2 | 0.355 | turn_on: locked(S), on(S) |
| switches | 3008 | 1d ⚑ | 2 | 2 | 2 | 0 | 0 | 0.355 | turn_on: locked(S) |
| switches | 3008 | 1g | 3 | 0 | 2 | 0 | 0 | 0.355 | turn_on: locked(S) |
| switches | 3009 | 1b | 3 | 0 | 2 | 0 | 2 | 0.37 | turn_on: locked(S), on(S) |
| switches | 3009 | 1c | 3 | 0 | 2 | 0 | 2 | 0.37 | turn_on: locked(S), on(S) |
| switches | 3009 | 1d | 3 | 2 | 2 | 0 | 0 | 0.37 | turn_on: locked(S) |
| switches | 3009 | 1g | 3 | 0 | 2 | 0 | 0 | 0.37 | turn_on: locked(S) |
| taxi_p1 | 3000 | 1b | 9 | 0 | 2 | 0 | 6 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3000 | 1c | 9 | 0 | 2 | 0 | 6 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3000 | 1d | 10 | 4 | 2 | 0 | 3 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3000 | 1g | 13 | 0 | 2 | 0 | 0 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3001 | 1b | 10 | 0 | 2 | 0 | 8 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3001 | 1c | 10 | 0 | 2 | 0 | 8 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3001 | 1d | 10 | 2 | 2 | 0 | 5 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3001 | 1g | 13 | 0 | 2 | 0 | 0 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3002 | 1b | 10 | 0 | 2 | 0 | 7 | 1.0 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3002 | 1c | 10 | 0 | 2 | 0 | 7 | 1.0 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3002 | 1d | 10 | 2 | 2 | 0 | 5 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3002 | 1g | 13 | 0 | 2 | 0 | 0 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3003 | 1b | 9 | 0 | 2 | 0 | 6 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3003 | 1c | 9 | 0 | 2 | 0 | 6 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3003 | 1d | 10 | 4 | 2 | 0 | 3 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3003 | 1g | 13 | 0 | 2 | 0 | 0 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3004 | 1b | 10 | 0 | 2 | 0 | 8 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3004 | 1c | 10 | 0 | 2 | 0 | 8 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3004 | 1d | 10 | 2 | 2 | 0 | 5 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3004 | 1g | 13 | 0 | 2 | 0 | 0 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3005 | 1b | 10 | 0 | 2 | 0 | 7 | 1.0 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3005 | 1c | 10 | 0 | 2 | 0 | 7 | 1.0 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3005 | 1d | 10 | 2 | 2 | 0 | 5 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3005 | 1g | 13 | 0 | 2 | 0 | 0 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3006 | 1b | 9 | 0 | 2 | 0 | 6 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3006 | 1c | 9 | 0 | 2 | 0 | 6 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3006 | 1d | 10 | 4 | 2 | 0 | 3 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3006 | 1g | 13 | 0 | 2 | 0 | 0 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3007 | 1b | 10 | 0 | 2 | 0 | 8 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3007 | 1c | 10 | 0 | 2 | 0 | 8 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3007 | 1d | 10 | 2 | 2 | 0 | 5 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3007 | 1g | 13 | 0 | 2 | 0 | 0 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3008 | 1b | 10 | 0 | 2 | 0 | 7 | 1.0 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3008 | 1c | 10 | 0 | 2 | 0 | 7 | 1.0 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3008 | 1d | 10 | 2 | 2 | 0 | 5 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3008 | 1g | 13 | 0 | 2 | 0 | 0 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3009 | 1b | 9 | 0 | 2 | 0 | 6 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3009 | 1c | 9 | 0 | 2 | 0 | 6 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3009 | 1d | 10 | 4 | 2 | 0 | 3 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p1 | 3009 | 1g | 13 | 0 | 2 | 0 | 0 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3000 | 1b | 9 | 0 | 2 | 0 | 6 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3000 | 1c | 9 | 0 | 2 | 0 | 6 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3000 | 1d | 10 | 2 | 2 | 0 | 4 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3000 | 1g | 13 | 0 | 2 | 0 | 0 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3001 | 1b | 10 | 0 | 2 | 0 | 8 | 0.8 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3001 | 1c | 10 | 0 | 2 | 0 | 8 | 0.8 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3001 | 1d | 10 | 2 | 2 | 0 | 5 | 0.8 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3001 | 1g | 13 | 0 | 2 | 0 | 0 | 0.8 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3002 | 1b | 10 | 0 | 2 | 0 | 7 | 0.8 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3002 | 1c | 10 | 0 | 2 | 0 | 7 | 0.8 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3002 | 1d | 10 | 2 | 2 | 0 | 5 | 0.8 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3002 | 1g | 13 | 0 | 2 | 0 | 0 | 0.8 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3003 | 1b | 9 | 0 | 2 | 0 | 6 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3003 | 1c | 9 | 0 | 2 | 0 | 6 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3003 | 1d | 10 | 2 | 2 | 0 | 4 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3003 | 1g | 13 | 0 | 2 | 0 | 0 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3004 | 1b | 10 | 0 | 2 | 0 | 8 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3004 | 1c | 10 | 0 | 2 | 0 | 8 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3004 | 1d | 10 | 2 | 2 | 0 | 5 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3004 | 1g | 13 | 0 | 2 | 0 | 0 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3005 | 1b | 10 | 0 | 2 | 0 | 7 | 0.85 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3005 | 1c | 10 | 0 | 2 | 0 | 7 | 0.85 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3005 | 1d | 10 | 2 | 2 | 0 | 5 | 0.85 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3005 | 1g | 13 | 0 | 2 | 0 | 0 | 0.85 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3006 | 1b | 9 | 0 | 2 | 0 | 6 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3006 | 1c | 9 | 0 | 2 | 0 | 6 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3006 | 1d | 10 | 2 | 2 | 0 | 4 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3006 | 1g | 13 | 0 | 2 | 0 | 0 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3007 | 1b | 10 | 0 | 2 | 0 | 8 | 0.9 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3007 | 1c | 10 | 0 | 2 | 0 | 8 | 0.9 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3007 | 1d | 10 | 2 | 2 | 0 | 5 | 0.9 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3007 | 1g | 13 | 0 | 2 | 0 | 0 | 0.9 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3008 | 1b | 10 | 0 | 2 | 0 | 7 | 0.9 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3008 | 1c | 10 | 0 | 2 | 0 | 7 | 0.9 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3008 | 1d | 10 | 2 | 2 | 0 | 5 | 0.9 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3008 | 1g | 13 | 0 | 2 | 0 | 0 | 0.9 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3009 | 1b | 9 | 0 | 2 | 0 | 6 | 0.9 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3009 | 1c | 9 | 0 | 2 | 0 | 6 | 0.9 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3009 | 1d | 10 | 2 | 2 | 0 | 4 | 0.9 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p2 | 3009 | 1g | 13 | 0 | 2 | 0 | 0 | 0.9 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3000 | 1b | 9 | 0 | 3 | 0 | 6 | 0.9 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3000 | 1c | 11 | 0 | 3 | 0 | 6 | 0.9 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3000 | 1d | 10 | 2 | 3 | 0 | 4 | 0.9 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3000 | 1g | 13 | 0 | 3 | 0 | 0 | 0.9 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3001 | 1b | 10 | 0 | 2 | 0 | 8 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3001 | 1c | 10 | 0 | 2 | 0 | 8 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3001 | 1d | 10 | 2 | 2 | 0 | 5 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3001 | 1g | 13 | 0 | 2 | 0 | 0 | 0.95 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3002 | 1b | 10 | 0 | 2 | 0 | 7 | 0.7 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3002 | 1c | 10 | 0 | 2 | 0 | 7 | 0.7 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3002 | 1d | 10 | 2 | 2 | 0 | 5 | 0.7 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3002 | 1g | 13 | 0 | 2 | 0 | 0 | 0.7 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3003 | 1b | 9 | 0 | 2 | 0 | 6 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3003 | 1c | 9 | 0 | 2 | 0 | 6 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3003 | 1d | 10 | 2 | 2 | 0 | 4 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3003 | 1g | 13 | 0 | 2 | 0 | 0 | 1.0 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3004 | 1b | 10 | 0 | 2 | 0 | 8 | 0.7 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3004 | 1c | 10 | 0 | 2 | 0 | 8 | 0.7 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3004 | 1d | 10 | 2 | 2 | 0 | 5 | 0.7 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3004 | 1g | 13 | 0 | 2 | 0 | 0 | 0.7 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3005 | 1b | 10 | 0 | 2 | 0 | 7 | 0.65 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3005 | 1c | 10 | 0 | 2 | 0 | 7 | 0.65 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3005 | 1d | 10 | 2 | 2 | 0 | 5 | 0.65 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3005 | 1g | 13 | 0 | 2 | 0 | 0 | 0.65 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3006 | 1b | 9 | 0 | 2 | 0 | 6 | 0.85 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3006 | 1c | 9 | 0 | 2 | 0 | 6 | 0.85 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3006 | 1d | 10 | 2 | 2 | 0 | 4 | 0.85 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3006 | 1g | 13 | 0 | 2 | 0 | 0 | 0.85 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3007 | 1b | 10 | 0 | 2 | 0 | 8 | 0.85 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3007 | 1c | 10 | 0 | 2 | 0 | 8 | 0.85 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3007 | 1d | 10 | 2 | 2 | 0 | 5 | 0.85 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3007 | 1g | 13 | 0 | 2 | 0 | 0 | 0.85 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3008 | 1b | 10 | 0 | 2 | 0 | 7 | 0.65 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3008 | 1c | 10 | 0 | 2 | 0 | 7 | 0.65 | pickup: at(P,Location), at(taxi,Location), in(P,taxi); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3008 | 1d | 10 | 2 | 2 | 0 | 5 | 0.65 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3008 | 1g | 13 | 0 | 2 | 0 | 0 | 0.65 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3009 | 1b | 9 | 0 | 2 | 0 | 6 | 0.55 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3009 | 1c | 9 | 0 | 2 | 0 | 6 | 0.55 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3009 | 1d | 10 | 2 | 2 | 0 | 4 | 0.55 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |
| taxi_p3 | 3009 | 1g | 13 | 0 | 2 | 0 | 0 | 0.55 | pickup: at(P,Location), at(taxi,Location); drop: at(taxi,Location), dest(P,Location) |

## 4. Learning speed

Steps to first reach 0.9 of the run's final success (min / median / max; "none": runs whose final success is 0). Round 0 trains on the starting DBN; the final training starts from scratch on the final DBN, so runs with the same kept set give the same curve there.

| setting | condition | round 0: steps to 0.9 of final | round 0: final success | final training: steps to 0.9 of final | final training: final success |
|---|---|---|---|---|---|
| grabber | 1b | - (none: 10) | 0 / 0 / 0 | 2001 / 2013 / 4011 (none: 0) | 1 / 1 / 1 |
| grabber | 1c | - (none: 10) | 0 / 0 / 0 | 2001 / 2013 / 4011 (none: 0) | 1 / 1 / 1 |
| grabber | 1d | - (none: 10) | 0 / 0 / 0 | 2001 / 2013 / 4011 (none: 0) | 1 / 1 / 1 |
| grabber | 1g | - (none: 10) | 0 / 0 / 0 | 2001 / 2013 / 4011 (none: 0) | 1 / 1 / 1 |
| switches | 1b | 2003 / 2033 / 6006 (none: 0) | 0.305 / 0.3375 / 0.4 | 2001 / 2019 / 6010 (none: 0) | 0.3 / 0.35 / 0.375 |
| switches | 1c | 2003 / 2033 / 6006 (none: 0) | 0.305 / 0.3375 / 0.4 | 2001 / 2019 / 6010 (none: 0) | 0.3 / 0.35 / 0.375 |
| switches | 1d | 2003 / 2033 / 6006 (none: 0) | 0.305 / 0.3375 / 0.4 | 2001 / 2019 / 6010 (none: 0) | 0.3 / 0.35 / 0.375 |
| switches | 1g | 2027 / 4002 / 6036 (none: 5) | 0 / 0.155 / 0.4 | 2001 / 2019 / 6010 (none: 0) | 0.3 / 0.35 / 0.375 |
| taxi_p1 | 1b | - (none: 10) | 0 / 0 / 0 | 85045 / 90030.5 / 100005 (none: 0) | 0.95 / 1 / 1 |
| taxi_p1 | 1c | - (none: 10) | 0 / 0 / 0 | 85045 / 90030.5 / 100005 (none: 0) | 0.95 / 1 / 1 |
| taxi_p1 | 1d | - (none: 10) | 0 / 0 / 0 | 85045 / 90030.5 / 100005 (none: 0) | 0.95 / 1 / 1 |
| taxi_p1 | 1g | - (none: 10) | 0 / 0 / 0 | 85045 / 90030.5 / 100005 (none: 0) | 0.95 / 1 / 1 |
| taxi_p2 | 1b | - (none: 10) | 0 / 0 / 0 | 90107 / 100028 / 100213 (none: 0) | 0.8 / 0.9 / 1 |
| taxi_p2 | 1c | - (none: 10) | 0 / 0 / 0 | 90107 / 100028 / 100213 (none: 0) | 0.8 / 0.9 / 1 |
| taxi_p2 | 1d | - (none: 10) | 0 / 0 / 0 | 90107 / 100028 / 100213 (none: 0) | 0.8 / 0.9 / 1 |
| taxi_p2 | 1g | - (none: 10) | 0 / 0 / 0 | 90107 / 100028 / 100213 (none: 0) | 0.8 / 0.9 / 1 |
| taxi_p3 | 1b | - (none: 10) | 0 / 0 / 0 | 90170 / 95140 / 100123 (none: 0) | 0.55 / 0.775 / 1 |
| taxi_p3 | 1c | - (none: 10) | 0 / 0 / 0 | 90170 / 95140 / 100123 (none: 0) | 0.55 / 0.775 / 1 |
| taxi_p3 | 1d | - (none: 10) | 0 / 0 / 0 | 90170 / 95140 / 100123 (none: 0) | 0.55 / 0.775 / 1 |
| taxi_p3 | 1g | - (none: 10) | 0 / 0 / 0 | 90170 / 95140 / 100123 (none: 0) | 0.55 / 0.775 / 1 |

Mean success over the seeds at each evaluation (nominal steps):

- grabber, 1b, round 0: 2000: 0.00, 4000: 0.00, 6000: 0.00, 8000: 0.00, 10000: 0.00
- grabber, 1b, final training: 2000: 0.96, 4000: 1.00, 6000: 1.00, 8000: 1.00, 10000: 1.00
- grabber, 1c, round 0: 2000: 0.00, 4000: 0.00, 6000: 0.00, 8000: 0.00, 10000: 0.00
- grabber, 1c, final training: 2000: 0.96, 4000: 1.00, 6000: 1.00, 8000: 1.00, 10000: 1.00
- grabber, 1d, round 0: 2000: 0.00, 4000: 0.00, 6000: 0.00, 8000: 0.00, 10000: 0.00
- grabber, 1d, final training: 2000: 0.96, 4000: 1.00, 6000: 1.00, 8000: 1.00, 10000: 1.00
- grabber, 1g, round 0: 2000: 0.00, 4000: 0.00, 6000: 0.00, 8000: 0.00, 10000: 0.00
- grabber, 1g, final training: 2000: 0.96, 4000: 1.00, 6000: 1.00, 8000: 1.00, 10000: 1.00
- switches, 1b, round 0: 2000: 0.33, 4000: 0.33, 6000: 0.34, 8000: 0.35, 10000: 0.34
- switches, 1b, final training: 2000: 0.35, 4000: 0.35, 6000: 0.33, 8000: 0.36, 10000: 0.34
- switches, 1c, round 0: 2000: 0.33, 4000: 0.33, 6000: 0.34, 8000: 0.35, 10000: 0.34
- switches, 1c, final training: 2000: 0.35, 4000: 0.35, 6000: 0.33, 8000: 0.36, 10000: 0.34
- switches, 1d, round 0: 2000: 0.33, 4000: 0.33, 6000: 0.34, 8000: 0.35, 10000: 0.34
- switches, 1d, final training: 2000: 0.35, 4000: 0.35, 6000: 0.33, 8000: 0.36, 10000: 0.34
- switches, 1g, round 0: 2000: 0.20, 4000: 0.27, 6000: 0.17, 8000: 0.28, 10000: 0.18
- switches, 1g, final training: 2000: 0.35, 4000: 0.35, 6000: 0.33, 8000: 0.36, 10000: 0.34
- taxi_p1, 1b, round 0: 5000: 0.01, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.00, 60000: 0.00, 65000: 0.00, 70000: 0.00, 75000: 0.00, 80000: 0.00, 85000: 0.00, 90000: 0.00, 95000: 0.00, 100000: 0.00
- taxi_p1, 1b, final training: 5000: 0.02, 10000: 0.01, 15000: 0.01, 20000: 0.00, 25000: 0.00, 30000: 0.01, 35000: 0.01, 40000: 0.02, 45000: 0.04, 50000: 0.04, 55000: 0.10, 60000: 0.17, 65000: 0.20, 70000: 0.40, 75000: 0.47, 80000: 0.71, 85000: 0.81, 90000: 0.91, 95000: 0.94, 100000: 0.99
- taxi_p1, 1c, round 0: 5000: 0.01, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.00, 60000: 0.00, 65000: 0.00, 70000: 0.00, 75000: 0.00, 80000: 0.00, 85000: 0.00, 90000: 0.00, 95000: 0.00, 100000: 0.00
- taxi_p1, 1c, final training: 5000: 0.02, 10000: 0.01, 15000: 0.01, 20000: 0.00, 25000: 0.00, 30000: 0.01, 35000: 0.01, 40000: 0.02, 45000: 0.04, 50000: 0.04, 55000: 0.10, 60000: 0.17, 65000: 0.20, 70000: 0.40, 75000: 0.47, 80000: 0.71, 85000: 0.81, 90000: 0.91, 95000: 0.94, 100000: 0.99
- taxi_p1, 1d, round 0: 5000: 0.01, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.00, 60000: 0.00, 65000: 0.00, 70000: 0.00, 75000: 0.00, 80000: 0.00, 85000: 0.00, 90000: 0.00, 95000: 0.00, 100000: 0.00
- taxi_p1, 1d, final training: 5000: 0.02, 10000: 0.01, 15000: 0.01, 20000: 0.00, 25000: 0.00, 30000: 0.01, 35000: 0.01, 40000: 0.02, 45000: 0.04, 50000: 0.04, 55000: 0.10, 60000: 0.17, 65000: 0.20, 70000: 0.40, 75000: 0.47, 80000: 0.71, 85000: 0.81, 90000: 0.91, 95000: 0.94, 100000: 0.99
- taxi_p1, 1g, round 0: 5000: 0.01, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.00, 60000: 0.00, 65000: 0.00, 70000: 0.00, 75000: 0.00, 80000: 0.00, 85000: 0.00, 90000: 0.00, 95000: 0.00, 100000: 0.00
- taxi_p1, 1g, final training: 5000: 0.02, 10000: 0.01, 15000: 0.01, 20000: 0.00, 25000: 0.00, 30000: 0.01, 35000: 0.01, 40000: 0.02, 45000: 0.04, 50000: 0.04, 55000: 0.10, 60000: 0.17, 65000: 0.20, 70000: 0.40, 75000: 0.47, 80000: 0.71, 85000: 0.81, 90000: 0.91, 95000: 0.94, 100000: 0.99
- taxi_p2, 1b, round 0: 5000: 0.00, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.00, 60000: 0.00, 65000: 0.00, 70000: 0.00, 75000: 0.00, 80000: 0.00, 85000: 0.00, 90000: 0.00, 95000: 0.00, 100000: 0.00
- taxi_p2, 1b, final training: 5000: 0.00, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.01, 60000: 0.01, 65000: 0.05, 70000: 0.08, 75000: 0.19, 80000: 0.25, 85000: 0.42, 90000: 0.73, 95000: 0.82, 100000: 0.90
- taxi_p2, 1c, round 0: 5000: 0.00, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.00, 60000: 0.00, 65000: 0.00, 70000: 0.00, 75000: 0.00, 80000: 0.00, 85000: 0.00, 90000: 0.00, 95000: 0.00, 100000: 0.00
- taxi_p2, 1c, final training: 5000: 0.00, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.01, 60000: 0.01, 65000: 0.05, 70000: 0.08, 75000: 0.19, 80000: 0.25, 85000: 0.42, 90000: 0.73, 95000: 0.82, 100000: 0.90
- taxi_p2, 1d, round 0: 5000: 0.00, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.00, 60000: 0.00, 65000: 0.00, 70000: 0.00, 75000: 0.00, 80000: 0.00, 85000: 0.00, 90000: 0.00, 95000: 0.00, 100000: 0.00
- taxi_p2, 1d, final training: 5000: 0.00, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.01, 60000: 0.01, 65000: 0.05, 70000: 0.08, 75000: 0.19, 80000: 0.25, 85000: 0.42, 90000: 0.73, 95000: 0.82, 100000: 0.90
- taxi_p2, 1g, round 0: 5000: 0.00, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.00, 60000: 0.00, 65000: 0.00, 70000: 0.00, 75000: 0.00, 80000: 0.00, 85000: 0.00, 90000: 0.00, 95000: 0.00, 100000: 0.00
- taxi_p2, 1g, final training: 5000: 0.00, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.01, 60000: 0.01, 65000: 0.05, 70000: 0.08, 75000: 0.19, 80000: 0.25, 85000: 0.42, 90000: 0.73, 95000: 0.82, 100000: 0.90
- taxi_p3, 1b, round 0: 5000: 0.00, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.00, 60000: 0.00, 65000: 0.00, 70000: 0.00, 75000: 0.00, 80000: 0.00, 85000: 0.00, 90000: 0.00, 95000: 0.00, 100000: 0.00
- taxi_p3, 1b, final training: 5000: 0.00, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.00, 60000: 0.01, 65000: 0.02, 70000: 0.04, 75000: 0.08, 80000: 0.18, 85000: 0.42, 90000: 0.57, 95000: 0.73, 100000: 0.78
- taxi_p3, 1c, round 0: 5000: 0.00, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.00, 60000: 0.00, 65000: 0.00, 70000: 0.00, 75000: 0.00, 80000: 0.00, 85000: 0.00, 90000: 0.00, 95000: 0.00, 100000: 0.00
- taxi_p3, 1c, final training: 5000: 0.00, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.00, 60000: 0.01, 65000: 0.02, 70000: 0.04, 75000: 0.08, 80000: 0.18, 85000: 0.42, 90000: 0.57, 95000: 0.73, 100000: 0.78
- taxi_p3, 1d, round 0: 5000: 0.00, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.00, 60000: 0.00, 65000: 0.00, 70000: 0.00, 75000: 0.00, 80000: 0.00, 85000: 0.00, 90000: 0.00, 95000: 0.00, 100000: 0.00
- taxi_p3, 1d, final training: 5000: 0.00, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.00, 60000: 0.01, 65000: 0.02, 70000: 0.04, 75000: 0.08, 80000: 0.18, 85000: 0.42, 90000: 0.57, 95000: 0.73, 100000: 0.78
- taxi_p3, 1g, round 0: 5000: 0.00, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.00, 60000: 0.00, 65000: 0.00, 70000: 0.00, 75000: 0.00, 80000: 0.00, 85000: 0.00, 90000: 0.00, 95000: 0.00, 100000: 0.00
- taxi_p3, 1g, final training: 5000: 0.00, 10000: 0.00, 15000: 0.00, 20000: 0.00, 25000: 0.00, 30000: 0.00, 35000: 0.00, 40000: 0.00, 45000: 0.00, 50000: 0.00, 55000: 0.00, 60000: 0.01, 65000: 0.02, 70000: 0.04, 75000: 0.08, 80000: 0.18, 85000: 0.42, 90000: 0.57, 95000: 0.73, 100000: 0.78
