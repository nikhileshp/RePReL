# LARGO on boxworld, 15000 in-scope rows per operator, planner episodes with random actions

| operator | seed | start | R / β parents | kept (model-irrelevant) | no cex left | (s,a) coverage | a*-drop (only where coverage holds) | rows | s |
|---|---|---|---|---|---|---|---|---|---|
| pick_key | 4 | empty | neighbor(Dir,K) | at(K,Location), at(Lock,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed) | yes | 58% | at(K,Location), at(Lock,Location), at(agent,Location) | 19723 | 310 |
| pick_key | 4 | pddl | neighbor(Dir,K) | at(K,Location), at(Lock,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed) | yes | 58% | at(K,Location), at(Lock,Location), at(agent,Location) | 19723 | 337 |
| unlock | 4 | empty | neighbor(Dir,L) | at(Key,Location), at(L,Location), at(agent,Location), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed) | yes | 61% | at(Key,Location), at(agent,Location) | 15043 | 339 |
| unlock | 4 | pddl | neighbor(Dir,L) | at(Key,Location), at(L,Location), at(agent,Location), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed) | yes | 61% | at(Key,Location), at(agent,Location) | 15043 | 306 |
