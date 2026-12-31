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

# The other domains and decision rule 2

December 31, 2026, 19:19 UTC. 137 more Haiku calls (212 in all), picks committed before the scores (0e5bc2fa, adf0e811). New larger validation maps, as above.

| Domain | version | run 0 | run 1 | run 2 | run 3 | run 4 | mean | complete runs only |
|---|---|---|---|---|---|---|---|---|
| MiniGrid (14x14, 18x18) | both | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** | 1.00 |
| | around | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Dungeon World (large room, 3 enemies) | both | 1.00 | .87 | 1.00 | 1.00 | - (attack_enemy) | **.77** | .97 |
| | around | .87 | .87 | .87 | 1.00 | 1.00 | .92 | .92 |

Office and Box World are still being scored.

**Decision: "around" stays the main method** (`main_method`). Rule 2 allows no domain to be more than .05 worse; Dungeon World is .146 worse, so the scores of the last two
domains cannot change it. **"Both" is not scored on the final maps.**

- The loss is one run: all 12 candidates of run 4 for `attack_enemy` can get into a loop, so the run counts as 0. The four complete runs are better than those of "around"
  (.97 and .92).
- Where nothing has to be removed, the LLM uses "around" almost only: MiniGrid 14 of 15 picks, Dungeon World 9 of 9, Box World 10 of 10, Office 9 of 10.
- **Seen after the scores, not applied:** two missing candidates (Gold Miner `mine` run 4, Dungeon World `attack_enemy` run 4) decide the result. More rounds for such runs, as "around"
  got them for its comparison rule, would be a new rule and would need new maps.

# Second and last decision, after asking again

December 31, 2026, 20:32 UTC. 5 more Haiku calls (217 in all), picks committed before the scores (4685c761), third set of larger validation maps.

- **Gold Miner `mine`, run 4:** two candidates of round 5 pass "plan starts"; the run is complete now.
- **Dungeon World `attack_enemy`, run 4:** none of the 12 new candidates passes (the best gets stuck from 3.2% of the states in which the plans begin the operator). The run counts as 0.

| Domain | version | run 0 | run 1 | run 2 | run 3 | run 4 | mean |
|---|---|---|---|---|---|---|---|
| Dungeon World (large room, 3 enemies) | both | 1.00 | .89 | 1.00 | 1.00 | - | **.78** |
| | around | .89 | .89 | .89 | 1.00 | 1.00 | .93 |

**Decision: "around" stays the main method.** Dungeon World is .155 worse and rule 2 allows .05, whatever the other five domains give (they are still being scored, for the table). "Both"
is not scored on the final maps and gets no learning curves. As written in the plan, there is no third decision.

**The other domains on the third set** (for the table; they came after the decision was committed):

| Domain | version | run 0 | run 1 | run 2 | run 3 | run 4 | mean |
|---|---|---|---|---|---|---|---|
| Gold Miner (8x8, 10x10) | both | 1.00 | 1.00 | .70 | 1.00 | 1.00 | **.94** |
| | around | .79 | .27 | .79 | .19 | .79 | .56 |
| CraftWorld, MiniGrid, Office | both and around | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Mean of these five domains: "both" .944, "around" .899 (Box World is still to come). So "both" meets the first half of rule 2 so far (the higher mean) and fails the second (no domain more
than .05 worse), because of the one run in Dungeon World without a loop-free candidate. The decision above does not change.
