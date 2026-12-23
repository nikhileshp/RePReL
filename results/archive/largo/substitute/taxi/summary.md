# Fixed-size substitution, taxi, 15000 rows, pddl start

| operator | seed | kept | variable-size | added | exact | a*-test (merged/disagree/untestable) | accepted | learner state |
|---|---|---|---|---|---|---|---|---|
| pickup | 0 | at(P,Location), at(Q,Location), at(taxi,Location), dest(Q,Location) | at(Q,Location), dest(Q,Location) | exists Q,Location. at(Q,Location) & at(taxi,Location) & not delivered(Q) | yes | - | yes | at(P,Location), at(taxi,Location), exists Q,Location. at(Q,Location) & at(taxi,Location) & not delivered(Q) |
| drop | 0 | at(taxi,Location), dest(P,Location) | - | - | yes | - | yes | at(taxi,Location), dest(P,Location) |
