# LARGO on office, 15000 in-scope rows per operator, planner episodes with random actions

| operator | seed | start | R / β parents | kept (model-irrelevant) | no cex left | (s,a) coverage | a*-drop (only where coverage holds) | rows | s |
|---|---|---|---|---|---|---|---|---|---|
| pickup | 0 | dfoci | at(X,Location), at(agent,Location), plant(Location), wall(Location,Dir) | at(X,Location), at(agent,Location), plant(Location), wall(Location,Dir) | yes | 95% | at(X,Location), at(agent,Location), plant(Location), wall(Location,Dir) | 36699 | 61 |
| deliver | 0 | dfoci | at(agent,Location), plant(Location), wall(Location,Dir) | at(agent,Location), plant(Location), wall(Location,Dir) | yes | 99% | at(agent,Location), plant(Location), wall(Location,Dir) | 15193 | 18 |
| pickup | 1 | dfoci | at(X,Location), at(agent,Location), plant(Location), wall(Location,Dir) | at(X,Location), at(agent,Location), plant(Location), wall(Location,Dir) | yes | 91% | at(X,Location), at(agent,Location), plant(Location), wall(Location,Dir) | 39616 | 74 |
| deliver | 1 | dfoci | at(agent,Location), plant(Location), wall(Location,Dir) | at(agent,Location), plant(Location), wall(Location,Dir) | yes | 99% | at(agent,Location), plant(Location), wall(Location,Dir) | 15095 | 19 |
| pickup | 2 | dfoci | at(X,Location), at(agent,Location), plant(Location), wall(Location,Dir) | at(X,Location), at(agent,Location), plant(Location), wall(Location,Dir) | yes | 92% | at(X,Location), at(agent,Location), plant(Location), wall(Location,Dir) | 32138 | 59 |
| deliver | 2 | dfoci | at(agent,Location), plant(Location), wall(Location,Dir) | at(agent,Location), plant(Location), wall(Location,Dir) | yes | 99% | at(agent,Location), plant(Location), wall(Location,Dir) | 15155 | 18 |
| pickup | 3 | dfoci | at(X,Location), at(agent,Location), plant(Location), wall(Location,Dir) | at(X,Location), at(agent,Location), plant(Location), wall(Location,Dir) | yes | 93% | at(X,Location), at(agent,Location), plant(Location), wall(Location,Dir) | 29084 | 50 |
| deliver | 3 | dfoci | at(agent,Location), plant(Location), wall(Location,Dir) | at(agent,Location), plant(Location), wall(Location,Dir) | yes | 99% | at(agent,Location), plant(Location), wall(Location,Dir) | 15028 | 18 |
| pickup | 4 | dfoci | at(X,Location), at(agent,Location), plant(Location), wall(Location,Dir) | at(X,Location), at(agent,Location), plant(Location), wall(Location,Dir) | yes | 93% | at(X,Location), at(agent,Location), plant(Location), wall(Location,Dir) | 33987 | 51 |
| deliver | 4 | dfoci | at(agent,Location), plant(Location), wall(Location,Dir) | at(agent,Location), plant(Location), wall(Location,Dir) | yes | 99% | at(agent,Location), plant(Location), wall(Location,Dir) | 15000 | 17 |
