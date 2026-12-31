# Both distances in one abstraction: first step

December 31, 2026, 12:27 UTC. Plan: `PLAN.md`. Gold Miner and CraftWorld, 5 LLM runs, 75 Haiku calls (300 candidates). New larger validation maps, seeds 920 to 935, 16 per
size; picks committed before (65ff6d37). The final maps have not been used. Whole task, zero-shot, normal limit, mean over sizes; "-": no loop-free
candidate for an operator, counts as 0.

| Domain | version | run 0 | run 1 | run 2 | run 3 | run 4 | mean |
|---|---|---|---|---|---|---|---|
| Gold Miner (8x8, 10x10) | both | 1.00 | 1.00 | .70 | 1.00 | - (mine) | **.74** |
| | around | .75 | .27 | .75 | .31 | .75 | .57 |
| CraftWorld (10x10, 12x12, 14x14) | both | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** |
| | around | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

**Decision rule 1** (Gold Miner at least +.10, CraftWorld at least -.02): +.174 and .000, so **go on**. Whether to do so is Nick's decision.

- **Within twice the plan** runs 0, 1 and 3 of "both" solve 1.00 in Gold Miner, too; "around" .00 to .31.
- **Which distance the picks use:** `reach` both in 5 of 5 runs; `get` both 2, around 2, through 1; `mine` around 3, none 1, no pick 1; CraftWorld `pick` around 4,
  both 1; `go_to` around 5. Example `reach`, run 0: the state asks with "around" whether the way is open, the action moves or fires closer along "through".
- **What is left in Gold Miner is `mine`:** all failures of run 2 end there (30% of the episodes, in circles or wandering; its pick uses no
  distance). In run 4 every candidate can get stuck, the best ones from .08% of the states in which the plans begin `mine`.
- **Limits:** two domains chosen because one of them showed the problem; five runs; the prompt of "both" was new in every round, so part of the difference
  may be chance between LLM runs.
