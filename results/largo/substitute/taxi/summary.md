# Fixed-size substitution, taxi, 15000 rows, pddl start

| operator | seed | kept | variable-size | added | exact | a*-test (merged/disagree/untestable) | accepted | learner state |
|---|---|---|---|---|---|---|---|---|
| pickup | 0 | at(P,Location), at(Q,Location), at(taxi,Location), dest(Q,Location) | at(Q,Location), dest(Q,Location) | dest(P,Location), exists Location. at(P,Location) & dest(Q,Location), exists Location. at(taxi,Location) & at(Q,Location), exists Location. at(taxi,Location) & dest(Q,Location), exists Location. dest(P,Location) & at(Q,Location) | no | 321/2/162 | no | at(P,Location), at(Q,Location), at(taxi,Location), dest(Q,Location) |
| drop | 0 | at(taxi,Location), dest(P,Location) | - | - | yes | - | yes | at(taxi,Location), dest(P,Location) |
