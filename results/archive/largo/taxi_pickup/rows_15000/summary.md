# Taxi pickup(P), 15000 rows of random play, 3 passengers

| features | start | method | R / beta parents | kept | no counterexample left | seconds |
|---|---|---|---|---|---|---|
| raw | empty | cmi | none | 0 | no | 1 |
| raw | empty | single | at(P,L), at(taxi,L) | 2 | no | 6 |
| raw | empty | single+fb | at(P,L), at(taxi,L) | 2 | no | 6 |
| raw | pddl | cmi | delivered(P), in(P,taxi) | 2 | no | 6 |
| raw | pddl | single | at(P,L), at(taxi,L) | 2 | no | 5 |
| raw | pddl | single+fb | at(P,L), at(taxi,L) | 2 | no | 5 |
| others_joins | empty | cmi | ∃L. at(taxi,L)∧at(P,L), ∃L. at(taxi,L)∧at(Q,L) | 5 | yes | 23 |
| others_joins | empty | single | ∃L. at(taxi,L)∧at(P,L), ∃L. at(taxi,L)∧at(Q,L) | 5 | yes | 38 |
| others_joins | empty | single+fb | ∃L. at(taxi,L)∧at(P,L), ∃L. at(taxi,L)∧at(Q,L) | 5 | yes | 38 |
| others_joins | pddl | cmi | delivered(P), ∃L. at(taxi,L)∧at(P,L), ∃L. at(taxi,L)∧at(Q,L), in(P,taxi) | 7 | yes | 40 |
| others_joins | pddl | single | at(P,L), at(taxi,L), ∃L. at(taxi,L)∧at(Q,L) | 4 | yes | 37 |
| others_joins | pddl | single+fb | at(P,L), at(taxi,L), ∃L. at(taxi,L)∧at(Q,L) | 4 | yes | 37 |

Seed 0, one dataset per feature set. Joins are logical (current state only). single = singleton, else join tie, else cover (conflict member leaving least mixing, fewest values on ties).
