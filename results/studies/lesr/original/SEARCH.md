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

**Round 1, accepted so far (4 in Gold Miner, 5 in CraftWorld): 9 of 9 contain a search over the task**, most of them called exact, with a cap on the
number of states. Gold Miner 0, 3 and 4 and CraftWorld 5 also return the first action of a shortest plan. The rest of round 1 and round 2 will be added after run 0.

For the comparison: our prompt forbids features that compute a plan (no search, no loops over cells to find routes), only the given distances
may be used. LESR's prompt invites complex calculations. A good result of LESR's networks from round 1 on may therefore come from a planner
that the LLM wrote from our description of the task, not from learned behavior.
