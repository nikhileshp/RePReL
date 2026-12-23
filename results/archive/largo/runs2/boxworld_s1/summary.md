# LARGO on boxworld, 15000 in-scope rows per operator, planner episodes with random actions

| operator | seed | start | R / β parents | kept (model-irrelevant) | no cex left | (s,a) coverage | a*-drop (only where coverage holds) | rows | s |
|---|---|---|---|---|---|---|---|---|---|
| pick_key | 1 | empty | neighbor(Dir,K) | at(K,Location), at(Lock,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed) | yes | 56% | at(K,Location), at(Lock,Location), at(agent,Location) | 16648 | 256 |
| pick_key | 1 | pddl | neighbor(Dir,K) | at(K,Location), at(Lock,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed) | yes | 56% | at(K,Location), at(Lock,Location), at(agent,Location) | 16648 | 283 |
| unlock | 1 | empty | neighbor(Dir,L) | at(Key,Location), at(L,Location), at(agent,Location), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed) | yes | 62% | at(Key,Location), at(agent,Location) | 15070 | 330 |
| unlock | 1 | pddl | neighbor(Dir,L) | at(Key,Location), at(L,Location), at(agent,Location), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed) | yes | 62% | at(Key,Location), at(agent,Location) | 15070 | 327 |
