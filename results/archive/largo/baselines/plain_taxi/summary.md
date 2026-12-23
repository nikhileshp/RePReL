# LARGO on taxi, 3 passengers, 15000 in-scope rows per operator, planner episodes with random actions

| operator | seed | start | R / β parents | kept (model-irrelevant) | no cex left | (s,a) coverage | a*-drop (only where coverage holds) | rows | s |
|---|---|---|---|---|---|---|---|---|---|
| pickup | 0 | empty | at(P,Location), at(taxi,Location) | at(P,Location), at(taxi,Location) | no | 97% | at(P,Location), at(taxi,Location) | 15046 | 6 |
| pickup | 0 | pddl | at(P,Location), at(taxi,Location) | at(P,Location), at(taxi,Location) | no | 97% | at(P,Location), at(taxi,Location) | 15046 | 4 |
| drop | 0 | empty | at(taxi,Location), dest(P,Location) | at(taxi,Location), dest(P,Location) | yes | 100% | at(taxi,Location), dest(P,Location) | 35983 | 15 |
| drop | 0 | pddl | at(taxi,Location), dest(P,Location) | at(taxi,Location), dest(P,Location) | yes | 100% | at(taxi,Location), dest(P,Location) | 35983 | 10 |
| pickup | 1 | empty | at(taxi,Location) | at(taxi,Location) | no | 100% | at(taxi,Location) | 15224 | 5 |
| pickup | 1 | pddl | at(P,Location), at(taxi,Location) | at(P,Location), at(taxi,Location) | no | 98% | at(P,Location), at(taxi,Location) | 15224 | 4 |
| drop | 1 | empty | at(taxi,Location) | at(taxi,Location) | no | 100% | at(taxi,Location) | 26951 | 8 |
| drop | 1 | pddl | at(taxi,Location), dest(P,Location) | at(taxi,Location), dest(P,Location) | yes | 100% | at(taxi,Location), dest(P,Location) | 26951 | 7 |
| pickup | 2 | empty | at(P,Location), at(taxi,Location) | at(P,Location), at(taxi,Location) | no | 98% | at(P,Location), at(taxi,Location) | 15767 | 9 |
| pickup | 2 | pddl | at(P,Location), at(taxi,Location) | at(P,Location), at(taxi,Location) | no | 98% | at(P,Location), at(taxi,Location) | 15767 | 8 |
| drop | 2 | empty | at(taxi,Location), dest(P,Location) | at(taxi,Location), dest(P,Location) | yes | 100% | at(taxi,Location), dest(P,Location) | 25450 | 13 |
| drop | 2 | pddl | at(taxi,Location), dest(P,Location) | at(taxi,Location), dest(P,Location) | yes | 100% | at(taxi,Location), dest(P,Location) | 25450 | 8 |
| pickup | 3 | empty | at(P,Location), at(taxi,Location) | at(P,Location), at(taxi,Location) | no | 98% | at(P,Location), at(taxi,Location) | 15262 | 7 |
| pickup | 3 | pddl | at(P,Location), at(taxi,Location) | at(P,Location), at(taxi,Location) | no | 98% | at(P,Location), at(taxi,Location) | 15262 | 4 |
| drop | 3 | empty | at(taxi,Location), dest(P,Location) | at(taxi,Location), dest(P,Location) | yes | 100% | at(taxi,Location), dest(P,Location) | 21929 | 12 |
| drop | 3 | pddl | at(taxi,Location), dest(P,Location) | at(taxi,Location), dest(P,Location) | yes | 100% | at(taxi,Location), dest(P,Location) | 21929 | 8 |
| pickup | 4 | empty | at(taxi,Location) | at(taxi,Location) | no | 100% | at(taxi,Location) | 15118 | 5 |
| pickup | 4 | pddl | at(P,Location), at(taxi,Location) | at(P,Location), at(taxi,Location) | no | 98% | at(P,Location), at(taxi,Location) | 15118 | 4 |
| drop | 4 | empty | at(taxi,Location), dest(P,Location) | at(taxi,Location), dest(P,Location) | yes | 100% | at(taxi,Location), dest(P,Location) | 25077 | 16 |
| drop | 4 | pddl | at(taxi,Location), dest(P,Location) | at(taxi,Location), dest(P,Location) | yes | 100% | at(taxi,Location), dest(P,Location) | 25077 | 7 |
