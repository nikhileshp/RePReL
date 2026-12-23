# LARGO on office, 15000 in-scope rows per operator, planner episodes with random actions

| operator | seed | start | R / β parents | kept (model-irrelevant) | no cex left | (s,a) coverage | a*-drop (only where coverage holds) | rows | s |
|---|---|---|---|---|---|---|---|---|---|
| pickup | 0 | empty | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 95% | at(X,Location), at(agent,Location) | 36699 | 71 |
| pickup | 0 | pddl | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 95% | at(X,Location), at(agent,Location) | 36699 | 43 |
| deliver | 0 | empty | at(agent,Location) | at(agent,Location) | yes | 99% | at(agent,Location) | 15193 | 18 |
| deliver | 0 | pddl | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 99% | at(agent,Location), office(Location) | 15193 | 10 |
| pickup | 1 | empty | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 91% | at(X,Location), at(agent,Location) | 39616 | 77 |
| pickup | 1 | pddl | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 91% | at(X,Location), at(agent,Location) | 39616 | 46 |
| deliver | 1 | empty | at(agent,Location) | at(agent,Location) | yes | 99% | at(agent,Location) | 15095 | 18 |
| deliver | 1 | pddl | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 99% | at(agent,Location), office(Location) | 15095 | 11 |
| pickup | 2 | empty | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 92% | at(X,Location), at(agent,Location) | 32138 | 61 |
| pickup | 2 | pddl | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 92% | at(X,Location), at(agent,Location) | 32138 | 37 |
| deliver | 2 | empty | at(agent,Location) | at(agent,Location) | yes | 99% | at(agent,Location) | 15155 | 18 |
| deliver | 2 | pddl | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 99% | at(agent,Location), office(Location) | 15155 | 10 |
| pickup | 3 | empty | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 93% | at(X,Location), at(agent,Location) | 29084 | 56 |
| pickup | 3 | pddl | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 93% | at(X,Location), at(agent,Location) | 29084 | 33 |
| deliver | 3 | empty | at(agent,Location) | at(agent,Location) | yes | 99% | at(agent,Location) | 15028 | 18 |
| deliver | 3 | pddl | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 99% | at(agent,Location), office(Location) | 15028 | 10 |
| pickup | 4 | empty | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 93% | at(X,Location), at(agent,Location) | 33987 | 63 |
| pickup | 4 | pddl | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 93% | at(X,Location), at(agent,Location) | 33987 | 39 |
| deliver | 4 | empty | at(agent,Location) | at(agent,Location) | yes | 99% | at(agent,Location) | 15000 | 18 |
| deliver | 4 | pddl | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 99% | at(agent,Location), office(Location) | 15000 | 10 |
