# Changed rules: what does the abstraction add over a policy written by the LLM?

Nick, December 31, 2026, 03:10 UTC (card "Which experiment should show what the abstraction adds?"): "Change the rewards or rules".
No LLM call.

**Question.** The LLM's written policy does as well as ours on larger maps (`studies/llm_policy/TABLE.md`). If a rule of the domain
changes, can our abstraction be kept and only its values be learned again, where the written policy stays wrong?

**Changes** (`reprel/rddl/changed.py`). Objects, facts, operators and the planner stay. Chosen by one test that looks at no method:
the policy that was optimal under the old rules must lose success on the training maps under the new ones, while the new optimal
policy still succeeds. Success on the training maps, old optimal policy | new optimal policy:

| Domain | New rule | Operators |
|---|---|---|
| Dungeon World | `defend` no longer blocks a strike | attack_enemy .31 / 1.00; get_key_in_door 1.00 / 1.00 |
| MiniGrid | the agent can only turn right | pickup .57 / 1.00; unlock .48 / 1.00 |
| Gold Miner | the bomb destroys gold, the laser does not | mine 0 / 1.00 on 3 of the 4 smallest maps, 0 / 0 on the fourth |

Left out by the same test: every change of a reward that was tried (defend, attack, a shot, a bomb, a turn or putting something down
costs 1 more: the old optimal policy keeps its success) and CraftWorld with the tools' roles swapped (.92 to .99).

**Compared**, all with the picks made before the change:

1. the written policy, unchanged;
2. ours with the old values;
3. ours with the same features and values learned again from data under the new rule;
4. greedy D2L with slack, unchanged, and with its features selected again on the new data.

A policy that the LLM writes again after being told the new rule needs LLM calls and Nick's approval; a reviewer will ask for it.

**Main number:** whole-task success on the fresh maps with the normal step limit, 3 minus 1, mean over the three domains, 95%
interval from resampling runs and maps. Whatever comes out is reported.

**Seen before this plan was written:** a pilot on MiniGrid's validation maps (40 starts), right turns only: pickup written .84, ours
.95 with old and with new values; unlock written .86, ours .98 with both. So there the features alone carried over.

**Second pilot, seen before any test run** (Dungeon World, attack_enemy, 40 validation starts, five runs, `defend` no longer blocks;
values learned again from the exact training maps, not yet from sampled data): written policy .08 (1.00 before the change), ours with
old values .31 (.97 before), ours with new values .97. get_key_in_door, one run: 1.00 for all three. Gold Miner has had no pilot.

## Addendum, December 31, 2026, 10:55 UTC: the same with "around"

Written before the policies with "around" were scored anywhere and before any result under a new rule with "around". The same three changes,
maps, starts, data under the new rule and seeds; no LLM call. Ours and the written policy use "around" and the picks of
`../main/PLAN.md` (no loop or failure from the plans' starts **under the old rules**, then validation; no pick = 0). Sides: policy, ours with old
values, ours with new values. D2L was selected on the new data with "through" only and is not repeated here; its numbers stay labeled so.
Main number as before: ours with new values minus the policy. `SAME_VERSION=around python -m reprel.rddl.changed_test test CHANGE`.
