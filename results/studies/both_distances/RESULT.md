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

**Box World on the third set of validation maps:** both versions 1.00 in all runs. Mean over the six domains: "both" .953, "around" .916. The decision stays: rule 2 fails on Dungeon World (-.155).

# Extra row on the final maps, zero-shot

Scored December 31, 2026 (scores finished 17:23 Central), picks committed before (8cae3842). **Added with Nick's yes after "both" had failed decision rule 2; "around" stays the main method.** This study's scorer; the numbers
for the paper come from the main table's code (`paper.py`).

| domain, limit | both (complete runs) | complete runs only | around | through, old picks | runs of both |
|---|---|---|---|---|---|
| goldminer, normal limit | 0.92 (5) | 0.92 | 0.48 | 0.97 | {'0': 1.0, '1': 1.0, '2': 0.59, '3': 1.0, '4': 1.0} |
| goldminer, twice the plan | 0.82 (5) | 0.82 | 0.09 | 0.90 | {'0': 1.0, '1': 1.0, '2': 0.09, '3': 1.0, '4': 1.0} |
| craftworld, normal limit | 1.00 (5) | 1.00 | 1.00 | 0.97 | {'0': 1.0, '1': 1.0, '2': 1.0, '3': 1.0, '4': 1.0} |
| craftworld, twice the plan | 1.00 (5) | 1.00 | 1.00 | 0.91 | {'0': 1.0, '1': 1.0, '2': 1.0, '3': 1.0, '4': 1.0} |
| minigrid, normal limit | 1.00 (5) | 1.00 | 1.00 | 0.92 | {'0': 1.0, '1': 1.0, '2': 1.0, '3': 1.0, '4': 1.0} |
| minigrid, twice the plan | 1.00 (5) | 1.00 | 1.00 | 0.92 | {'0': 1.0, '1': 1.0, '2': 1.0, '3': 1.0, '4': 1.0} |
| dungeon, normal limit | 0.75 (4) | 0.94 | 0.90 | 0.85 | {'0': 0.96, '1': 0.86, '2': 0.96, '3': 0.96} |
| dungeon, twice the plan | 0.75 (4) | 0.94 | 0.90 | 0.85 | {'0': 0.96, '1': 0.86, '2': 0.96, '3': 0.96} |
| boxworld, normal limit | 1.00 (5) | 1.00 | 1.00 | 0.94 | {'0': 1.0, '1': 1.0, '2': 1.0, '3': 1.0, '4': 1.0} |
| office, normal limit | 1.00 (5) | 1.00 | 1.00 | 0.98 | {'0': 1.0, '1': 1.0, '2': 1.0, '3': 1.0, '4': 1.0} |
| office, twice the plan | 1.00 (5) | 1.00 | 1.00 | 0.97 | {'0': 1.0, '1': 1.0, '2': 1.0, '3': 1.0, '4': 1.0} |
mean of six domains, normal limit: both, around, through 0.945 0.897 0.938
goldminer episodes that fail: {'mine loop': 0.083}
craftworld episodes that fail: {}
minigrid episodes that fail: {}
dungeon episodes that fail: {'get_key_in_door loop': 0.044, 'get_key_in_door unseen': 0.018}
office episodes that fail: {}

- **Gold Miner .92 instead of .48,** and .82 instead of .09 within twice the plan. What is left fails in `mine` of run 2 (.083 of all episodes).
- **Dungeon World .75 instead of .90,** because run 4 has no loop-free candidate for `attack_enemy`. Its four complete runs reach .94.
- The other four domains are at 1.00 for both. Mean over six domains .945, "around" .897, "through" with its old picks (no loop filter) .938.
