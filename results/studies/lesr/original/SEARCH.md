# Do LESR's features compute a plan?

Read by hand, Dec 31, 07:50 UTC, no LLM call, run 0. "Map": shortest paths between cells, where digging or a missing tool may cost extra. "Task": a search over
the state of the task (place, what is held, where the tools lie, partly which rocks and trees are left) with the rules of the actions, so a planner.
`revise_state` calls the search in every case, so it runs at every step.

**Round 0, 100k steps of training: 12 of 12 accepted answers contain a search, 3 of them over the task.**

| Domain | Answer | Search | Over | Finished training episodes |
|---|---|---|---|---|
| Gold Miner | 1 | Dijkstra | map | 0 |
| | 3 | Dijkstra, whole plan (tools, digging; does not remember dug cells) | task | .85 |
| | 4 | Dijkstra | map | .85 |
| | 5 | Dijkstra, whole plan (tools, digging), counts its kinds of actions | task | .85 |
| | 6 | Dijkstra | map | .21 |
| | 7 | Dijkstra | map | 0 |
| CraftWorld | 2 | Dijkstra | map | .23 |
| | 3 | breadth first | map | .02 |
| | 4 | breadth first, exact plan of the whole task | task | .46 |
| | 5 | breadth first | map | .91 |
| | 7 | Dijkstra | map | .30 |
| | 8 | breadth first | map | .37 |

**Rounds 1 and 2, complete for run 0 (added Dec 31, 22:50 UTC).** Round 1: 12 of 12 accepted answers contain a search over the task. Round 2: 11 of 12; the
other one (CraftWorld 5) searches paths on the map. Over all three rounds 36 of 36 accepted answers contain a search, 26 of them over the task.

**The answers behind the final networks**, both of round 2: Gold Miner 8 computes the exact number of remaining actions and one flag per kind of action
that begins an optimal plan; CraftWorld 0 does an exact breadth-first search over the whole task state and gives one flag for the first action of
an optimal plan (move north, south, west, east, pick up, drop). So the best action is one of the inputs of the network.

For the comparison: our prompt forbids features that compute a plan (no search, no loops over cells to find routes), only the given distances
may be used. LESR's prompt invites complex calculations. A good result of LESR's networks from round 1 on may therefore come from a planner
that the LLM wrote from our description of the task, not from learned behavior.
