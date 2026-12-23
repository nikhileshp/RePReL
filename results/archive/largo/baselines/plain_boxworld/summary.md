# LARGO on boxworld, 15000 in-scope rows per operator, planner episodes with random actions

| operator | seed | start | R / β parents | kept (model-irrelevant) | no cex left | (s,a) coverage | a*-drop (only where coverage holds) | rows | s |
|---|---|---|---|---|---|---|---|---|---|
| pick_key | 0 | empty | neighbor(Dir,K) | at(K,Location), at(agent,Location), neighbor(Dir,K) | no | 83% | at(K,Location), at(agent,Location) | 16408 | 26 |
| pick_key | 0 | pddl | neighbor(Dir,K) | at(K,Location), at(agent,Location), neighbor(Dir,K) | no | 83% | at(K,Location), at(agent,Location) | 16408 | 27 |
| unlock | 0 | empty | neighbor(Dir,L) | at(L,Location), at(agent,Location), neighbor(Dir,L) | no | 86% | at(L,Location), at(agent,Location) | 15032 | 24 |
| unlock | 0 | pddl | neighbor(Dir,L) | at(L,Location), at(agent,Location), neighbor(Dir,L) | no | 86% | at(L,Location), at(agent,Location) | 15032 | 38 |
| pick_key | 1 | empty | neighbor(Dir,K) | at(K,Location), at(agent,Location), neighbor(Dir,K) | no | 83% | at(K,Location), at(agent,Location) | 16648 | 46 |
| pick_key | 1 | pddl | neighbor(Dir,K) | at(K,Location), at(agent,Location), neighbor(Dir,K) | no | 83% | at(K,Location), at(agent,Location) | 16648 | 45 |
| unlock | 1 | empty | neighbor(Dir,L) | at(L,Location), at(agent,Location), neighbor(Dir,L) | no | 86% | at(L,Location), at(agent,Location) | 15070 | 37 |
| unlock | 1 | pddl | neighbor(Dir,L) | at(L,Location), at(agent,Location), neighbor(Dir,L) | no | 86% | at(L,Location), at(agent,Location) | 15070 | 47 |
| pick_key | 2 | empty | neighbor(Dir,K) | at(K,Location), at(agent,Location), neighbor(Dir,K) | no | 85% | at(K,Location), at(agent,Location) | 19109 | 35 |
| pick_key | 2 | pddl | neighbor(Dir,K) | at(K,Location), at(agent,Location), neighbor(Dir,K) | no | 85% | at(K,Location), at(agent,Location) | 19109 | 32 |
| unlock | 2 | empty | neighbor(Dir,L) | at(L,Location), at(agent,Location), neighbor(Dir,L) | no | 87% | at(L,Location), at(agent,Location) | 15012 | 24 |
| unlock | 2 | pddl | neighbor(Dir,L) | at(L,Location), at(agent,Location), neighbor(Dir,L) | no | 87% | at(L,Location), at(agent,Location) | 15012 | 38 |
| pick_key | 3 | empty | neighbor(Dir,K) | at(K,Location), at(agent,Location), neighbor(Dir,K) | no | 81% | at(K,Location), at(agent,Location) | 15008 | 37 |
| pick_key | 3 | pddl | neighbor(Dir,K) | at(K,Location), at(agent,Location), neighbor(Dir,K) | no | 81% | at(K,Location), at(agent,Location) | 15008 | 44 |
| unlock | 3 | empty | neighbor(Dir,L) | at(L,Location), at(agent,Location), neighbor(Dir,L) | no | 86% | at(L,Location), at(agent,Location) | 15932 | 30 |
| unlock | 3 | pddl | neighbor(Dir,L) | at(L,Location), at(agent,Location), neighbor(Dir,L) | no | 86% | at(L,Location), at(agent,Location) | 15932 | 31 |
| pick_key | 4 | empty | neighbor(Dir,K) | at(K,Location), at(agent,Location), neighbor(Dir,K) | no | 86% | at(K,Location), at(agent,Location) | 19723 | 39 |
| pick_key | 4 | pddl | neighbor(Dir,K) | at(K,Location), at(agent,Location), neighbor(Dir,K) | no | 86% | at(K,Location), at(agent,Location) | 19723 | 39 |
| unlock | 4 | empty | neighbor(Dir,L) | at(L,Location), at(agent,Location), neighbor(Dir,L) | no | 86% | at(L,Location), at(agent,Location) | 15043 | 29 |
| unlock | 4 | pddl | neighbor(Dir,L) | at(L,Location), at(agent,Location), neighbor(Dir,L) | no | 86% | at(L,Location), at(agent,Location) | 15043 | 39 |
