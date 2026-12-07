# Office runs (README 3e)

`at(X,Location)` -> reward / -> terminated: in the start, in the final DBN (removed in round r). Definitions in `scripts/dynabs_exp1_office.py`.

| condition | seed | operator | start: reward / termination | final: reward / termination | `at(X,Location)` kept; parent of | rounds | missing | wrong | spurious | success (fitted) | return (last evaluation) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1g | 3000 | deliver | no / no | no / no | no; - | 2 | 4 | 0 | 0 | 0.0 | -3168.0 |
| 1g | 3000 | pickup | no / no | no / no | no; - | 2 | 3 | 0 | 0 | 0.0 | -3168.0 |
| 1g | 3001 | deliver | no / no | no / no | no; - | 2 | 4 | 0 | 0 | 0.0 | -1572.5 |
| 1g | 3001 | pickup | no / no | no / no | no; - | 2 | 3 | 0 | 0 | 0.0 | -1572.5 |
| 1g | 3002 | deliver | no / no | no / no | no; - | 2 | 4 | 0 | 0 | 0.0 | -2528.5 |
| 1g | 3002 | pickup | no / no | no / no | no; - | 2 | 3 | 0 | 0 | 0.0 | -2528.5 |
| 1g | 3003 | deliver | no / no | no / no | no; - | 2 | 4 | 0 | 0 | 0.0 | -1567.5 |
| 1g | 3003 | pickup | no / no | no / no | no; - | 2 | 3 | 0 | 0 | 0.0 | -1567.5 |
| 1g | 3004 | deliver | no / no | no / no | no; - | 2 | 4 | 0 | 0 | 0.0 | -2069.0 |
| 1g | 3004 | pickup | no / no | no / no | no; - | 2 | 3 | 0 | 0 | 0.0 | -2069.0 |
| 1g | 3005 | deliver | no / no | no / no | no; - | 2 | 4 | 0 | 0 | 0.0 | -2011.0 |
| 1g | 3005 | pickup | no / no | no / no | no; - | 2 | 3 | 0 | 0 | 0.0 | -2011.0 |
| 1g | 3006 | deliver | no / no | no / no | no; - | 2 | 4 | 0 | 0 | 0.0 | -1728.5 |
| 1g | 3006 | pickup | no / no | no / no | no; - | 2 | 3 | 0 | 0 | 0.0 | -1728.5 |
| 1g | 3007 | deliver | no / no | no / no | no; - | 2 | 4 | 0 | 0 | 0.0 | -2432.0 |
| 1g | 3007 | pickup | no / no | no / no | no; - | 2 | 3 | 0 | 0 | 0.0 | -2432.0 |
| 1g | 3008 | deliver | no / no | no / no | no; - | 2 | 4 | 0 | 0 | 0.0 | -2496.0 |
| 1g | 3008 | pickup | no / no | no / no | no; - | 2 | 3 | 0 | 0 | 0.0 | -2496.0 |
| 1g | 3009 | deliver | no / no | no / no | no; - | 2 | 4 | 0 | 0 | 0.0 | -2709.0 |
| 1g | 3009 | pickup | no / no | no / no | no; - | 2 | 3 | 0 | 0 | 0.0 | -2709.0 |
| 1b | 3000 | deliver | no / no | no / no | no; at(X,Location) | 2 | 5 | 0 | 4 | 1.0 | 23.1 |
| 1b | 3000 | pickup | no / no | no / no | yes; delivered(X); with(X) | 2 | 4 | 0 | 4 | 1.0 | 23.1 |
| 1b | 3001 | deliver | no / no | no / no | no; at(X,Location); delivered(X); with(X) | 2 | 4 | 0 | 2 | 1.0 | 35.6 |
| 1b | 3001 | pickup | no / no | no / no | yes; delivered(X); with(X) | 2 | 4 | 0 | 5 | 1.0 | 35.6 |
| 1b | 3002 | deliver | no / no | no / no | yes; at(X,Location); delivered(X) | 2 | 4 | 0 | 3 | 1.0 | 43.5 |
| 1b | 3002 | pickup | no / no | no / no | yes; delivered(X); with(X) | 2 | 4 | 0 | 4 | 1.0 | 43.5 |
| 1b | 3003 | deliver | no / no | no / no | no; at(X,Location) | 2 | 5 | 0 | 4 | 1.0 | 55.75 |
| 1b | 3003 | pickup | no / no | no / no | yes; delivered(X); with(X) | 2 | 4 | 0 | 4 | 1.0 | 55.75 |
| 1b | 3004 | deliver | no / no | no / no | no; at(X,Location); delivered(X); with(X) | 2 | 4 | 0 | 2 | 1.0 | 34.5 |
| 1b | 3004 | pickup | no / no | no / no | yes; delivered(X); with(X) | 2 | 4 | 0 | 5 | 1.0 | 34.5 |
| 1b | 3005 | deliver | no / no | no / no | yes; at(X,Location); delivered(X) | 2 | 4 | 0 | 3 | 1.0 | 20.8 |
| 1b | 3005 | pickup | no / no | no / no | yes; delivered(X); with(X) | 2 | 4 | 0 | 4 | 1.0 | 20.8 |
| 1b | 3006 | deliver | no / no | no / no | no; at(X,Location) | 2 | 5 | 0 | 4 | 1.0 | 30.05 |
| 1b | 3006 | pickup | no / no | no / no | yes; delivered(X); with(X) | 2 | 4 | 0 | 4 | 1.0 | 30.05 |
| 1b | 3007 | deliver | no / no | no / no | no; at(X,Location); delivered(X); with(X) | 2 | 4 | 0 | 2 | 1.0 | 34.25 |
| 1b | 3007 | pickup | no / no | no / no | yes; delivered(X); with(X) | 2 | 4 | 0 | 5 | 1.0 | 34.25 |
| 1b | 3008 | deliver | no / no | no / no | yes; at(X,Location); delivered(X) | 2 | 4 | 0 | 3 | 1.0 | 28.4 |
| 1b | 3008 | pickup | no / no | no / no | yes; delivered(X); with(X) | 2 | 4 | 0 | 4 | 1.0 | 28.4 |
| 1b | 3009 | deliver | no / no | no / no | no; at(X,Location) | 2 | 5 | 0 | 4 | 1.0 | 28.4 |
| 1b | 3009 | pickup | no / no | no / no | yes; delivered(X); with(X) | 2 | 4 | 0 | 4 | 1.0 | 28.4 |
| 1d | 3000 | deliver | yes / no | no (removed r0) / no | no; at(X,Location) | 2 | 4 | 0 | 1 | 1.0 | 23.1 |
| 1d | 3000 | pickup | no / no | no / no | yes; delivered(X); with(X) | 2 | 4 | 0 | 3 | 1.0 | 23.1 |
| 1d | 3001 | deliver | no / no | no / no | no; at(X,Location) | 2 | 4 | 0 | 2 | 1.0 | 35.6 |
| 1d | 3001 | pickup | no / no | no / no | yes; with(X) | 2 | 4 | 0 | 2 | 1.0 | 35.6 |
| 1d | 3002 | deliver | no / no | no / no | no; at(X,Location); delivered(X) | 2 | 4 | 0 | 1 | 1.0 | 19.45 |
| 1d | 3002 | pickup | no / no | no / no | yes; delivered(X); with(X) | 2 | 4 | 0 | 3 | 1.0 | 19.45 |
| 1d | 3003 | deliver | yes / no | no (removed r0) / no | no; at(X,Location) | 2 | 4 | 0 | 1 | 1.0 | 55.75 |
| 1d | 3003 | pickup | no / no | no / no | yes; delivered(X); with(X) | 2 | 4 | 0 | 3 | 1.0 | 55.75 |
| 1d | 3004 | deliver | no / no | no / no | no; at(X,Location) | 2 | 4 | 0 | 2 | 1.0 | 34.5 |
| 1d | 3004 | pickup | no / no | no / no | yes; with(X) | 2 | 4 | 0 | 2 | 1.0 | 34.5 |
| 1d | 3005 | deliver | no / no | no / no | no; at(X,Location); delivered(X) | 2 | 4 | 0 | 1 | 1.0 | 28.25 |
| 1d | 3005 | pickup | no / no | no / no | yes; delivered(X); with(X) | 2 | 4 | 0 | 3 | 1.0 | 28.25 |
| 1d | 3006 | deliver | yes / no | no (removed r0) / no | no; at(X,Location) | 2 | 4 | 0 | 1 | 1.0 | 30.05 |
| 1d | 3006 | pickup | no / no | no / no | yes; delivered(X); with(X) | 2 | 4 | 0 | 3 | 1.0 | 30.05 |
| 1d | 3007 | deliver | no / no | no / no | no; with(X) | 2 | 4 | 0 | 2 | 1.0 | 34.25 |
| 1d | 3007 | pickup | no / no | no / no | yes; with(X) | 2 | 4 | 0 | 2 | 1.0 | 34.25 |
| 1d | 3008 | deliver | no / no | no / no | no; at(X,Location); delivered(X) | 2 | 4 | 0 | 1 | 1.0 | 21.35 |
| 1d | 3008 | pickup | no / no | no / no | yes; delivered(X); with(X) | 2 | 4 | 0 | 3 | 1.0 | 21.35 |
| 1d | 3009 | deliver | yes / no | no (removed r0) / no | no; at(X,Location) | 2 | 4 | 0 | 1 | 1.0 | 28.4 |
| 1d | 3009 | pickup | no / no | no / no | yes; delivered(X); with(X) | 2 | 4 | 0 | 3 | 1.0 | 28.4 |
| 1g+static | 3000 | deliver | yes / yes | yes / yes | yes; reward; terminated | 2 | 3 | 0 | 0 | 1.0 | 41.0 |
| 1g+static | 3000 | pickup | yes / yes | yes / yes | yes; reward; terminated | 2 | 2 | 0 | 0 | 1.0 | 41.0 |
| 1g+static | 3001 | deliver | yes / yes | yes / yes | yes; reward; terminated | 2 | 3 | 0 | 0 | 1.0 | 35.5 |
| 1g+static | 3001 | pickup | yes / yes | yes / yes | yes; reward; terminated | 2 | 2 | 0 | 0 | 1.0 | 35.5 |
| 1g+static | 3002 | deliver | yes / yes | yes / yes | yes; reward; terminated | 2 | 3 | 0 | 0 | 1.0 | 43.5 |
| 1g+static | 3002 | pickup | yes / yes | yes / yes | yes; reward; terminated | 2 | 2 | 0 | 0 | 1.0 | 43.5 |
| 1g+static | 3003 | deliver | yes / yes | yes / yes | yes; reward; terminated | 2 | 3 | 0 | 0 | 1.0 | 41.1 |
| 1g+static | 3003 | pickup | yes / yes | yes / yes | yes; reward; terminated | 2 | 2 | 0 | 0 | 1.0 | 41.1 |
| 1g+static | 3004 | deliver | yes / yes | yes / yes | yes; reward; terminated | 2 | 3 | 0 | 0 | 1.0 | 14.65 |
| 1g+static | 3004 | pickup | yes / yes | yes / yes | yes; reward; terminated | 2 | 2 | 0 | 0 | 1.0 | 14.65 |
| 1g+static | 3005 | deliver | yes / yes | yes / yes | yes; reward; terminated | 2 | 3 | 0 | 0 | 1.0 | 20.8 |
| 1g+static | 3005 | pickup | yes / yes | yes / yes | yes; reward; terminated | 2 | 2 | 0 | 0 | 1.0 | 20.8 |
| 1g+static | 3006 | deliver | yes / yes | yes / yes | yes; reward; terminated | 2 | 3 | 0 | 0 | 1.0 | 36.3 |
| 1g+static | 3006 | pickup | yes / yes | yes / yes | yes; reward; terminated | 2 | 2 | 0 | 0 | 1.0 | 36.3 |
| 1g+static | 3007 | deliver | yes / yes | yes / yes | yes; reward; terminated | 2 | 3 | 0 | 0 | 1.0 | 29.1 |
| 1g+static | 3007 | pickup | yes / yes | yes / yes | yes; reward; terminated | 2 | 2 | 0 | 0 | 1.0 | 29.1 |
| 1g+static | 3008 | deliver | yes / yes | yes / yes | yes; reward; terminated | 2 | 3 | 0 | 0 | 1.0 | 28.4 |
| 1g+static | 3008 | pickup | yes / yes | yes / yes | yes; reward; terminated | 2 | 2 | 0 | 0 | 1.0 | 28.4 |
| 1g+static | 3009 | deliver | yes / yes | yes / yes | yes; reward; terminated | 2 | 3 | 0 | 0 | 1.0 | 26.75 |
| 1g+static | 3009 | pickup | yes / yes | yes / yes | yes; reward; terminated | 2 | 2 | 0 | 0 | 1.0 | 26.75 |
