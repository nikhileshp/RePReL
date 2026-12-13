# LARGO on office, 15000 in-scope rows per operator, planner episodes with random actions

| operator | seed | start | R / β parents | kept (model-irrelevant) | no cex left | (s,a) coverage | a*-drop (only where coverage holds) | rows | s |
|---|---|---|---|---|---|---|---|---|---|
| pickup | 0 | empty | at(agent,Location) | at(agent,Location) | no | 99% | at(agent,Location) | 36699 | 12 |
| pickup | 0 | pddl | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 95% | at(X,Location), at(agent,Location) | 36699 | 11 |
| deliver | 0 | empty | at(agent,Location) | at(agent,Location) | yes | 99% | at(agent,Location) | 15193 | 5 |
| deliver | 0 | pddl | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 99% | at(agent,Location), office(Location) | 15193 | 2 |
| pickup | 1 | empty | at(agent,Location) | at(agent,Location) | no | 99% | at(agent,Location) | 39616 | 14 |
| pickup | 1 | pddl | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 91% | at(X,Location), at(agent,Location) | 39616 | 13 |
| deliver | 1 | empty | at(agent,Location) | at(agent,Location) | yes | 99% | at(agent,Location) | 15095 | 5 |
| deliver | 1 | pddl | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 99% | at(agent,Location), office(Location) | 15095 | 3 |
| pickup | 2 | empty | at(agent,Location) | at(agent,Location) | no | 99% | at(agent,Location) | 32138 | 13 |
| pickup | 2 | pddl | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 92% | at(X,Location), at(agent,Location) | 32138 | 13 |
| deliver | 2 | empty | at(agent,Location) | at(agent,Location) | yes | 99% | at(agent,Location) | 15155 | 6 |
| deliver | 2 | pddl | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 99% | at(agent,Location), office(Location) | 15155 | 3 |
| pickup | 3 | empty | at(agent,Location) | at(agent,Location) | no | 99% | at(agent,Location) | 29084 | 12 |
| pickup | 3 | pddl | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 93% | at(X,Location), at(agent,Location) | 29084 | 9 |
| deliver | 3 | empty | at(agent,Location) | at(agent,Location) | yes | 99% | at(agent,Location) | 15028 | 6 |
| deliver | 3 | pddl | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 99% | at(agent,Location), office(Location) | 15028 | 3 |
| pickup | 4 | empty | at(agent,Location) | at(agent,Location) | no | 100% | at(agent,Location) | 33987 | 13 |
| pickup | 4 | pddl | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 93% | at(X,Location), at(agent,Location) | 33987 | 11 |
| deliver | 4 | empty | at(agent,Location) | at(agent,Location) | yes | 99% | at(agent,Location) | 15000 | 7 |
| deliver | 4 | pddl | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 99% | at(agent,Location), office(Location) | 15000 | 3 |
