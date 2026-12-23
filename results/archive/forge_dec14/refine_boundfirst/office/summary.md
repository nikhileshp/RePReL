# LARGO on office, 15000 in-scope rows per operator, planner episodes with random actions

| operator | seed | start | R / β parents | kept (model-irrelevant) | no cex left | (s,a) coverage | a*-drop (only where coverage holds) | rows | s |
|---|---|---|---|---|---|---|---|---|---|
| pickup | 0 | empty | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 95% | at(X,Location), at(agent,Location) | 36699 | 93 |
| pickup | 0 | pddl | at(X,Location), at(agent,Location) | at(X,Location), at(agent,Location) | yes | 95% | at(X,Location), at(agent,Location) | 36699 | 59 |
| deliver | 0 | empty | at(agent,Location) | at(agent,Location) | yes | 99% | at(agent,Location) | 15193 | 23 |
| deliver | 0 | pddl | at(agent,Location), office(Location) | at(agent,Location), office(Location) | yes | 99% | at(agent,Location), office(Location) | 15193 | 14 |
