# Fixed-size substitution, boxworld, 15000 rows, pddl start

| operator | seed | kept | variable-size | added | exact | a*-test (merged/disagree/untestable) | accepted | learner state |
|---|---|---|---|---|---|---|---|---|
| pick_key | 0 | at(K,Location), at(Q,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed) | at(Q,Location) | neighbor(Dir,Sensed), any direction(Q,Dir), exists Lock. open(Lock) & inside(Lock,K), exists Dir. neighbor(Dir,K) & direction(K,Dir) | no | 324/12/198 | no | at(K,Location), at(Q,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed) |
| unlock | 0 | at(Key,Location), at(agent,Location), neighbor(Dir,L) | at(Key,Location) | at(L,Location), neighbor(Dir,Sensed) | yes | - | yes | at(L,Location), at(agent,Location), neighbor(Dir,L), neighbor(Dir,Sensed) |
