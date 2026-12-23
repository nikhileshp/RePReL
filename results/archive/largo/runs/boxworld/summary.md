# LARGO on boxworld, 15000 in-scope rows per operator, planner episodes with random actions

| operator | seed | start | R / β parents | kept (model-irrelevant) | no cex left | (s,a) coverage | a*-drop (only where coverage holds) | rows | s |
|---|---|---|---|---|---|---|---|---|---|
| pick_key | 0 | empty | neighbor(Dir,K) | at(K,Location), at(Q,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed) | yes | 56% | at(K,Location), at(Q,Location), at(agent,Location) | 16408 | 220 |
| pick_key | 0 | pddl | neighbor(Dir,K) | at(K,Location), at(Q,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed) | yes | 56% | at(K,Location), at(Q,Location), at(agent,Location) | 16408 | 230 |
| unlock | 0 | empty | neighbor(Dir,L) | at(Key,Location), at(agent,Location), neighbor(Dir,L) | yes | 60% | at(Key,Location), at(agent,Location) | 15032 | 130 |
| unlock | 0 | pddl | neighbor(Dir,L) | at(Key,Location), at(agent,Location), neighbor(Dir,L) | yes | 60% | at(Key,Location), at(agent,Location) | 15032 | 171 |
| pick_key | 1 | empty | neighbor(Dir,K) | at(K,Location), at(Q,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed) | yes | 56% | at(K,Location), at(Q,Location), at(agent,Location) | 16648 | 220 |
| pick_key | 1 | pddl | neighbor(Dir,K) | at(K,Location), at(Q,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed) | yes | 56% | at(K,Location), at(Q,Location), at(agent,Location) | 16648 | 236 |
| unlock | 1 | empty | neighbor(Dir,L) | at(Key,Location), at(agent,Location), neighbor(Dir,L) | yes | 62% | at(Key,Location), at(agent,Location) | 15070 | 123 |
| unlock | 1 | pddl | neighbor(Dir,L) | at(Key,Location), at(agent,Location), neighbor(Dir,L) | yes | 62% | at(Key,Location), at(agent,Location) | 15070 | 170 |
| pick_key | 2 | empty | neighbor(Dir,K) | at(K,Location), at(Q,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed) | yes | 58% | at(K,Location), at(Q,Location), at(agent,Location) | 19109 | 244 |
| pick_key | 2 | pddl | neighbor(Dir,K) | at(K,Location), at(Q,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed) | yes | 58% | at(K,Location), at(Q,Location), at(agent,Location) | 19109 | 262 |
| unlock | 2 | empty | neighbor(Dir,L) | at(Key,Location), at(agent,Location), neighbor(Dir,L) | yes | 61% | at(Key,Location), at(agent,Location) | 15012 | 127 |
| unlock | 2 | pddl | neighbor(Dir,L) | at(Key,Location), at(agent,Location), neighbor(Dir,L) | yes | 61% | at(Key,Location), at(agent,Location) | 15012 | 166 |
| pick_key | 3 | empty | neighbor(Dir,K) | at(K,Location), at(Lock,Location), at(Q,Location), at(agent,Location), direction(Lock,Dir), neighbor(Dir,K) | yes | 56% | at(K,Location), at(Lock,Location), at(agent,Location) | 15008 | 228 |
| pick_key | 3 | pddl | neighbor(Dir,K) | at(K,Location), at(Lock,Location), at(Q,Location), at(agent,Location), direction(Lock,Dir), neighbor(Dir,K) | yes | 56% | at(K,Location), at(Lock,Location), at(agent,Location) | 15008 | 225 |
| unlock | 3 | empty | neighbor(Dir,L) | at(Key,Location), at(agent,Location), neighbor(Dir,L) | yes | 63% | at(Key,Location), at(agent,Location) | 15932 | 131 |
| unlock | 3 | pddl | neighbor(Dir,L) | at(Key,Location), at(agent,Location), neighbor(Dir,L) | yes | 63% | at(Key,Location), at(agent,Location) | 15932 | 177 |
| pick_key | 4 | empty | neighbor(Dir,K) | at(K,Location), at(Q,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed) | yes | 58% | at(K,Location), at(Q,Location), at(agent,Location) | 19723 | 262 |
| pick_key | 4 | pddl | neighbor(Dir,K) | at(K,Location), at(Q,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed) | yes | 58% | at(K,Location), at(Q,Location), at(agent,Location) | 19723 | 277 |
| unlock | 4 | empty | neighbor(Dir,L) | at(Key,Location), at(agent,Location), neighbor(Dir,L) | yes | 61% | at(Key,Location), at(agent,Location) | 15043 | 125 |
| unlock | 4 | pddl | neighbor(Dir,L) | at(Key,Location), at(agent,Location), neighbor(Dir,L) | yes | 61% | at(Key,Location), at(agent,Location) | 15043 | 173 |
