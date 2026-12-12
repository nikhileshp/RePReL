# LARGO on office, 15000 in-scope rows per operator, planner episodes with random actions

| operator | seed | start | R / β parents | kept (model-irrelevant) | no cex left | (s,a) coverage | a*-drop (only where coverage holds) | rows | s |
|---|---|---|---|---|---|---|---|---|---|
| pickup | 0 | empty | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 97% | at(X,Location), at(agent,Location) | 25122 | 44 |
| pickup | 0 | pddl | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 97% | at(X,Location), at(agent,Location) | 25122 | 28 |
| deliver | 0 | empty | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 100% | at(agent,Location), office(Location) | 15078 | 19 |
| deliver | 0 | pddl | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 100% | at(agent,Location), office(Location) | 15078 | 11 |
| pickup | 1 | empty | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 96% | at(X,Location), at(agent,Location) | 29977 | 53 |
| pickup | 1 | pddl | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 96% | at(X,Location), at(agent,Location) | 29977 | 34 |
| deliver | 1 | empty | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 100% | at(agent,Location), office(Location) | 15132 | 20 |
| deliver | 1 | pddl | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 100% | at(agent,Location), office(Location) | 15132 | 11 |
| pickup | 2 | empty | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 97% | at(X,Location), at(agent,Location) | 31282 | 54 |
| pickup | 2 | pddl | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 97% | at(X,Location), at(agent,Location) | 31282 | 34 |
| deliver | 2 | empty | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 100% | at(agent,Location), office(Location) | 15242 | 20 |
| deliver | 2 | pddl | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 100% | at(agent,Location), office(Location) | 15242 | 11 |
| pickup | 3 | empty | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 97% | at(X,Location), at(agent,Location) | 28589 | 50 |
| pickup | 3 | pddl | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 97% | at(X,Location), at(agent,Location) | 28589 | 31 |
| deliver | 3 | empty | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 100% | at(agent,Location), office(Location) | 15110 | 21 |
| deliver | 3 | pddl | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 100% | at(agent,Location), office(Location) | 15110 | 11 |
| pickup | 4 | empty | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 96% | at(agent,Location) | 26558 | 47 |
| pickup | 4 | pddl | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 96% | at(agent,Location) | 26558 | 30 |
| deliver | 4 | empty | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 100% | at(agent,Location), office(Location) | 15052 | 19 |
| deliver | 4 | pddl | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 100% | at(agent,Location), office(Location) | 15052 | 11 |
