# The main comparisons with "around" as the main distance

Written December 31, 2026, 08:50 UTC, before any of these LLM calls and before any score of "around" on the final maps was seen here.

**Why.** Nick, 08:26 UTC: "show both distances but main is around". The comparisons with no feedback, LESR-style feedback and the policy
written by the LLM existed for "through" only, and in the new Office our own method had no run with "around". Nick, 08:34 UTC, on the card
"Which studies should I repeat with 'around'?": "Also LESR-style, 520 calls".

**Calls**, Haiku, the prompts and code of the first studies, only the distance differs (`SAME_VERSION=around`). Five runs, six domains; Taxi has
no obstacles besides walls, so both distances are the same there and its runs with "through" stand in both tables.

| Side | Rounds | Calls |
|---|---|---|
| ours (feedback about optimal actions), Office only; the other domains have these runs | 1 to 3 | 30 |
| no feedback: the prompt of round 1 again; round 1 is ours | 2 and 3 | 140 |
| LESR-style feedback; round 1 is ours | 2 and 3 | 140 |
| the LLM writes the policy | 1 to 3 | 210 |

Each study stops at its number. An answer that cannot be read may be repeated from the 20 extra calls that Nick allowed (`../EXTRA_CALLS.md`).

**Pick rule, the same for every side and both distances** (that of `../learning_rate/PLAN.md`, tenth and eleventh addendum): only candidates
whose policy gets into no loop, failure or state without an action from the training states in which a training plan begins the subtask (Taxi, Box
World: from every training state). Of these the highest success on the validation maps, two decimals; then the fewest abstract states (a
policy has none: the order on the training maps); then the earlier one. A run without a candidate for some operator has failed and counts as 0.
The rule before December 31 (validation success only) is shown as a second table, since "through" was first scored with it.

**Test.** The final maps, whole task, normal step limit (`../no_feedback/FINAL_TEST.md`), mean over sizes, then domains. Intervals: runs and maps
resampled (`same_no_feedback.both`).

**Main comparisons, "around", first pick rule:** ours minus no feedback, minus LESR-style feedback, minus the policy. A difference is claimed
only if its 95% interval excludes 0. For feedback the bar of the first study stays: at least +.05 as well. "Through" is shown next to it.

**Known before this plan:** all scores of "through" with the old rule, ours with "through" under the new rule, and the validation results of our
"around" candidates in five domains. So the rule was not chosen blindly for "through".

**After it, without LLM calls:** the test with changed rules (`../changed_rules`) with "around" for our method and the policy.
