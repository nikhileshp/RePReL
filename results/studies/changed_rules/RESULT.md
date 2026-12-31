# Result: a rule changes (December 31, 2026)

By PLAN.md, no LLM call. Whole task, fresh larger maps, normal step limit, 5 runs of ours and of the written policy, one selection of greedy D2L with
slack. New values come from 1,000,000 sampled steps on the training maps under the new rule. All policies were picked before the change. Every start stays
solvable. Added after the plan: the column "same features, new data" for D2L; its size and rule stay as picked before.

| Change | Policy written by the LLM | Ours, old values | Ours, new values | D2L, unchanged | D2L, same features, new data | D2L, selected again |
|---|---|---|---|---|---|---|
| dungeon: defend no longer blocks a strike | 0.000 | 0.000 | 0.844 | 0.000 | 0.041 | 0.047 |
| minigrid: the agent can only turn right | 0.689 | 0.934 | 0.934 | 0.934 | 0.934 | 0.934 |
| goldminer: the bomb destroys gold and the laser does not | 0.000 | 0.000 | 0.169 | 0.000 | 0.000 | 0.413 |
new minus policy: +0.419 [+0.329, +0.531]
new minus old: +0.337 [+0.268, +0.440]
old minus policy: +0.082 [+0.035, +0.133]
new minus d2l_old: +0.337 [+0.268, +0.440]
new minus d2l_new: +0.324 [+0.254, +0.428]
new minus d2l_again: +0.184 [+0.111, +0.288]

- **Main number, ours with new values minus the written policy: +.419 [+.329, +.531].** The interval covers runs and maps, not the choice of the three changes.
- **Dungeon World:** the written policy and ours with old values defend until the agent dies; with new values ours is as good as before the change (.844).
- **MiniGrid:** new values add nothing, the old ones already work. D2L does the same.
- **Gold Miner: ours adapts in one run of five** (.76; the others 0 to .06). In runs 1 to 3 the agent moves back and forth forever in `mine`. In the
  two picks whose code was read (runs 0 and 1) the features know the distance to the bomb and to the gold and not to the laser, which the new rule needs.
  D2L selected again gets .41.
- **What can be said:** learning the values again is enough where the facts in the features are still the right ones. Where the new rule needs another fact,
  the features have to change too. The plan's comparison with a policy that the LLM writes again under the new rule is not done (LLM calls, not approved).
