# Fixed-size substitution, boxworld, 15000 rows, empty,pddl start

| operator | seed | start | kept | variable-size | added | exact for replaced | a*-test (merged/disagree/untestable) | accepted | learner state | state model-irrelevant (H of failing targets) |
|---|---|---|---|---|---|---|---|---|---|---|
| pick_key | 0 | empty | at(K,Location), at(Lock,Location), at(agent,Location), neighbor(Dir,K) | at(Lock,Location) | neighbor(Dir,Sensed), at(K,Location) | yes | - | yes | at(K,Location), at(agent,Location), neighbor(Dir,Sensed) | no: neighbor(Dir,Sensed) 0.080 |
| pick_key | 0 | pddl | at(K,Location), at(Lock,Location), at(agent,Location) | at(Lock,Location) | neighbor(Dir,Sensed), at(K,Location) | yes | - | yes | at(K,Location), at(agent,Location), neighbor(Dir,Sensed) | no: neighbor(Dir,Sensed) 0.080 |
