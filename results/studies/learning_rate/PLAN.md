# One learning rate for few-shot: plan

Written December 30, 2026, before any run of this study. No LLM call. Reason: in `same_facts`,
few-shot is often below zero-shot, and success jumps between checkpoints (`exploratory/`).

## Settings

The update is Q(x, b) <- Q(x, b) + a * (target - Q(x, b)) for an abstract state x and action b.

1. `0.1`: a = 0.1, as now
2. `0.01`: a = 0.01
3. `shrink`: a = 0.1 / (1 + n / 50), n = number of updates of this pair (x, b), this one included

Everything else stays: exploration 0.1, discount 0.99, 50,000 steps, success every 5,000 steps,
start from the training values, "through", learning in the abstract table.

## Choice

ONE setting for all seven domains and for both methods: LLM (rule so far, 5 runs) and D2L greedy
(size 8), 3 seeds (0 to 2). LLM candidates: `proposals_v2`, Dungeon World `proposals_v3`.

**Measure:** success on the whole task, mean over the ten checkpoints after step 0. Mean over maps,
seeds and runs within a domain and method, then over the 14 pairs of domain and method. The highest
mean wins; if two are within .005, the one with the higher worst domain-method pair.

**Maps, none of them a test map of the final comparison:**

| Domain | Maps for the choice |
|---|---|
| MiniGrid | held-out validation maps "10x10 few" (branch claude/project-thread-u6f9u9) |
| Box World | held-out validation maps "eight few" (same branch) |
| CraftWorld, Gold Miner, Dungeon World, Office, Taxi | training maps |

The validation maps of the last five domains are among the usual test maps, so they are not used.
On training maps the agent starts from values that were learned on the same maps. That can show
whether a setting damages good values, but hardly whether it learns something new. This may favor
small rates, and is a limit of the choice.

## Test, after the choice

Usual test maps of `same_facts`, all seven domains, LLM (5 runs) and D2L greedy, 5 seeds each:
the chosen setting and 0.1, each with transfer and from scratch, whole curves saved.

- **From scratch:** the same abstraction and setting; every value starts at 0.
- Curves for 0.1 with transfer exist already (`score_proposals_v2`, `score_proposals_v3`) and are
  taken from there after a check that rerunning some of them gives the same numbers.
- If 0.1 is chosen, only the from-scratch runs are new.

Reported per domain and method: zero-shot, last point, mean over the ten checkpoints, from scratch.
No setting is changed after a test score is seen. `exploratory/` was run on test maps (Office,
CraftWorld, MiniGrid) before this plan and suggested the third setting; it is not evidence.

## Addendum: choice on validation maps, test on new maps

Written December 30, 2026, before any run it describes. Nick, Dec 30: "You can use validation to choose
the learning rate." The choice above and its numbers stay. The test run on the usual maps was stopped:
CraftWorld and Dungeon World are complete (`test/`), Office had 6 of 180 jobs; no test score of this
study had been looked at when this was written.

**Success measure.** *Normal limit*: the whole task is done within the step limit the learner has, 300
steps in the five grid domains, and in Taxi and Box World the limit `same_facts` uses (100 steps
per passenger or per lock). It needs no exact solver. *Twice*: done within twice the
steps of the plan's shortest way, the measure of `same_facts` in the grid domains; it needs an exact
solver. Both are read off the same episode. In Taxi and Box World only the normal limit exists.

**Choice.** The same three settings, one setting for everything, mean over the ten checkpoints, 14
domain-method pairs, 3 seeds, LLM (rule so far, 5 runs) and D2L greedy (size 8), same tie rule. The
normal limit decides; the choice under *twice* is shown as a check. Maps: the held-out validation maps
of `results/studies/validation/PLAN.md` in all seven domains: 6x6 few, 8x8, 10x10 few, large room,
new places, eight few (Box World), five_2p (Taxi).

**Final test.** The new test maps of the validation study, not the usual ones: Gold Miner 8x8, 10x10,
12x12 new; CraftWorld 10x10, 12x12, 14x14 new; MiniGrid 12x12, 16x16, 20x20 new; Dungeon World large room
new, 3 enemies new; Office new places new, 6 items new; Box World three, four, ten new; Taxi
six_walls_2p (used before; there is no new Taxi map).

- LLM, 5 runs: the rule so far, and the validation pick. D2L: greedy size 8, and its validation pick.
- **Validation pick with the normal limit:** as in the validation study, but the share of starts from
  which the operator ends in success within the normal limit instead of twice the fewest steps.
  Ties (equal to two decimals): smallest share of unseen states, then the rule so far (LLM) or the
  study's order (D2L). Reported: how many picks differ from the saved ones.
- Zero-shot; few-shot with 0.1, with the chosen setting, and with the chosen setting from scratch.
  5 seeds, whole curves, both measures. If 0.1 is chosen, one few-shot column is left out.

## Second addendum: a learner without abstraction

Written December 30, 2026, before any of its runs, after the first three domains of the final test
(Dungeon World, CraftWorld, Office) had been seen: there the LLM's abstraction from scratch was nearly
as good as with transfer. This baseline shows what the abstraction itself gives.

Q-learning with one table entry per real state, operator call and action; every value starts at 0.
Same operator sequence, rewards, exploration 0.1, discount 0.99, 50,000 steps, checkpoints, starts, maps
and both success measures as the other methods. The new maps of a set are learned together, as for the
others; entries of different maps are separate.

- **Rates:** 0.1, `shrink` = 0.1 / (1 + n / 50), and 1 (the domains are deterministic).
- **Choice:** one setting for all seven domains, on the validation maps, 3 seeds, highest mean over the
  ten checkpoints and seven domains with the normal limit. All three numbers are reported.
- **Test:** the chosen setting, new test maps, 5 seeds.
- **D2L:** skipped in the final test from Gold Miner on, because D2L is being selected again with the
  slack of its paper. Its finished numbers are kept as "old D2L, optimal steps only".

## Third addendum: why carried-over values can be worse than a start from zero, and more rates

Written December 30, 2026, before the runs it describes. Nick, Dec 30: why does learning from scratch
do better than few-shot; if the learning rate is the reason, change it and use the best one.

**Already seen.** In the final test, from scratch ends above the carried-over start in MiniGrid and
slightly in CraftWorld 10x10 and 14x14 (`shrink`). A trace on MiniGrid's validation map (validation picks, 5
runs, 3 seeds, `shrink`) gave this success after 0 / 1,000 / 5,000 / 50,000 steps:

| start | 0 | 1,000 | 5,000 | 50,000 |
|---|---|---|---|---|
| training values | .84 | .49 | .64 | .92 |
| zero | .00 | .07 | .51 | .84 |
| training values, rate 0.01 | .84 | .81 | .29 | .58 |
| training values minus their maximum ("level") | .84 | .91 | .89 | .83 |

**Hypothesis.** The order of the training values is right, but they are too high for the new map. The
pair the policy uses is corrected downwards first, falls below wrong pairs that were not tried yet, and
these must be tried one after the other. If so, "level" (same order, nothing above 0) avoids the drop at
any reasonable rate, and no rate alone does.

**Runs.** Validation maps of all seven domains, validation picks of the LLM (5 runs), 3 seeds, 50,000
steps, normal limit. Starts: training values, zero, "level". Rates a / (1 + n / c), written a/c, or
constant: 0.5/50, 1/1, 0.1, 0.1/250, 0.1/50 (= `shrink`), 0.1/10, 0.01, 0.001.

**Choice.** For each start, the rate with the highest mean over the ten checkpoints after step 0 and the
seven domains; within .005, the one with the higher worst domain. A rate so small that the policy hardly
changes keeps the zero-shot success without learning; 0.001 is in the list to show this, and is
not eligible. Whether "level" is used in the final comparison is Nick's decision, because it changes the
start of every method that carries values over. No test map is used here.

## Addendum: values lowered at the start (Dec 30)
Nick: "Why is learning from scratch doing better than few shot ... If the learning rate is the reason
change it". Traces on two new test maps (MiniGrid 16x16, CraftWorld 10x10, `trace_values.py`) show
that the values from the training maps are above the true values of the larger maps. The most used
action, usually the right one, is corrected first and falls below the others.

- New start `low`: per operator, every carried-over value (and the default of unseen pairs) minus the
  operator's largest value. The order, and so the zero-shot policy, does not change.
- Choice on the VALIDATION maps only (`lowered_start.py`): starts `warm`, `low`, `scratch`; rates
  .1, .01, .1/(1+n/50); validation pick, 5 runs. One start and one rate for all domains: the best mean.
- Then the test maps, up to 1M steps, for `warm`, `low` and `scratch`; all three are reported,
  whatever the result. The idea came from looking at test maps, which has to be said with the result.

**Note, before any result of the seven-domain comparison was read.** This addendum and the third were
written independently on the same day. "Level" and `low` are the same start; the name is `low` from now
on. The seven-domain comparison (`new_maps.py starts`, results in `starts_validation/`) has the three
starts with the eight rates of the third addendum, so the three rates above are a part of it.

## Fourth addendum: up to 1M steps

Written December 30, 2026, before any run it describes and before the result of the seven-domain
comparison of starts and rates was read. The 50,000-step results stay as they are.

- **Steps and checkpoints**, agreed with the GRL runs, the same in every domain: 0, 5k, 10k, 25k, 50k,
  100k, 200k, 300k, 500k, 750k, 1M.
- **Maps:** the new test maps of the final test. **Success:** within the normal limit and within twice
  the plan's steps (Taxi and Box World: normal limit). 5 seeds. "Through".
- **Starts:** `warm`, `low`, `scratch`. All are reported, whatever the result. **Rate:** one for all
  domains, methods and starts of the learners with an abstraction: the one of the three starts' eligible
  rates with the highest mean over the three starts, seven domains and ten checkpoints in the validation
  comparison (LLM), with its tie rule. The best rate per start is reported next to it.
- **Learners, in this order:** LLM (validation pick, 5 runs) and no abstraction (from scratch, rate 1);
  D2L with optimal steps only, its validation pick (`d2l-held`), left out of the final test above;
  D2L with slack, its validation pick (`held` of `results/studies/validation/d2l_slack2`), each domain
  when its pick exists. The two D2L versions are separate columns.
- **D2L with slack, zero-shot:** its own policy, the transitions it calls good, for `held` and `paper`.
  Learning starts from the mean training values on the same features, so step 0 of its curve is
  another policy, and is reported separately.
- **Order of the domains:** MiniGrid, CraftWorld, Gold Miner, then the rest.

The learner is `longer.py`. It saves the random state, position, values, counts, pair ids and members
after every checkpoint. Checked before the runs, one seed: with the old checkpoints all jobs of the seven
domains (LLM validation picks, carried over and from scratch, `shrink`; no abstraction, rate 1) give
exactly the saved 50,000-step curves; and a job stopped after 10,000 steps and continued in a new process
ends at 20,000 steps in the same state as one that was not stopped.

**Change, before the result of the seven-domain comparison was read.** Nick, Dec 30, 20:01Z: "So normalize
the values but keep order the same". `low` (minus the operator's largest value, no rescaling) is the main
few-shot version of the LLM and of both D2L versions; `scratch` and `warm` are comparisons. The rate is
the eligible one with the highest mean of `low` over the seven domains and ten checkpoints (within .005:
the higher worst domain). Order of the 1M-step runs: `low`, `scratch`, `warm`.

**Rates, after the validation comparison and before any test run.** Every start has its own best eligible
rate of the validation maps, one per start for all domains and for the LLM and both D2L versions: `low`
0.01 (.975), `scratch` 0.1/250 (.881), `warm` 0.5/50 (.879); no abstraction: 1, as chosen before. This
replaces "the rate of `low` for all starts". Order: `low`, `scratch`, no abstraction, `warm`; within each,
MiniGrid, CraftWorld, Gold Miner, then the rest; the LLM first, then D2L, then D2L with slack.

**Memory.** Every visited state was kept, which takes too much memory in 1M steps. From step 50,000 on the
grid environments forget the states every 20,000 steps and build them again when needed. The actions of
such a state can come in another order, which changes only the random choice between equal values; the
table without abstraction keeps the names of a state's actions. A first version of this change identified
them by position, which was wrong; the check against the saved curves found it, before any test run.
Because of this, the first 50,000 steps are checked against the saved curves with the final code again,
and jobs are resumed from 50,000 steps on.

The checks with the final code, before the first test run: 187 of 187 curves of the first 50,000 steps
equal the saved ones, and 21 of 21 jobs (three learners, seven domains) stopped after 65,000 steps and
continued in a new process equal the ones not stopped at 110,000 steps, with their whole state.

**D2L with slack is on hold** (Dec 30, 20:56Z): its selection hit the time limit of the solver and is
repeated, so the picks can change. None of its 1M-step runs had started. The zero-shot scores of Office and
CraftWorld made with the first picks are kept in `slack_zero_before_repeat/` and are not results.

**Office and Taxi are out of the 1M-step runs** (Dec 30, 22:55 UTC), for all methods and starts: Office gets
new rules (plants block and cost), and both get harder test maps. None of their 1M-step jobs had started. The
other five domains go on in the same order, and means over domains are over these five. The finished
50,000-step results stay (`final/`, `ground_final/`, the validation comparisons), with these marks:
Office is "old rules", Taxi is "old test maps". The rates were chosen with both domains included.

## Fifth addendum: 5M steps, and a shrinking rate for the lowered start

Written December 30, 2026, before any run it describes. Nick, 23:07 UTC: "You can add more steps in these big
environments to show that learning will level off later". Seen before: the 1M-step curves of the lowered
start in MiniGrid and CraftWorld and 10 curves of Gold Miner. In CraftWorld 48 of 75 curves fall below
.30 at some checkpoint and 7 are there at 1M steps; the others stay near zero-shot. So it is open whether
learning levels off with a constant rate; the result is reported either way.

**1. Up to 5M steps.** Test maps, picks, starts and rates of the fourth addendum, further checkpoints 1.5M, 2M,
3M, 4M, 5M. Order: CraftWorld with `low` (0.01), 5 seeds, all 75 curves; then `scratch` (0.1/250) and no
abstraction (1). MiniGrid and Gold Miner after that, 3 seeds first. A job goes on from its state at 1M
steps if that was kept, else it starts again, and its first 1M steps must equal the saved curve.

**2. A shrinking rate, chosen without test maps.** Validation maps of the test maps' sizes: CraftWorld 10x10,
12x12, 14x14; MiniGrid 14x14, 18x18; Gold Miner 8x8, 10x10; 4 maps each, drawn like the "new" sets with the
seeds 800 to 803. None of them occurs in a training, validation, test, "new" or "fresh" set (compared by
their atoms without the agent). 3 seeds, 1M steps, the checkpoints of the 1M-step runs, normal limit.
- `low`, for the LLM (validation picks, 5 runs) and for D2L with optimal steps only (`d2l-held`): 0.01;
  0.01/(1+n/1000); 0.01/(1+n/10000), n = updates of the entry. D2L with slack later, when its picks are final.
- `scratch`, LLM: its own rate 0.1/(1+n/250), which shrinks already, and the two longer tails
  0.1/(1+n/1000) and 0.1/(1+n/10000).
- **Choice:** every method and start its own rate, one for all domains: the highest mean success over the
  checkpoints from 200k on, mean over sizes, then domains. If two are within .005, the one with fewer curves
  below .30 at 1M steps. Also reported: that share, and the mean absolute change between neighboring
  checkpoints from 200k on.

**3.** If a shrinking rate wins for `low`, it runs on the test maps up to 5M steps as an additional version. The
curves with 0.01 are still reported.

## Sixth addendum: distances "around", zero-shot

Written December 30, 2026, before any of its scores. Reason: on the "new" CraftWorld maps nearly all failures of
the "through" picks are loops, and in 84% of them an obstacle stands on every way that looks shorter. So that
nobody picks the better version per domain, "around" is scored in all grid domains with two versions and
unchanged rules: MiniGrid, Dungeon World, CraftWorld, Gold Miner (Office has one version and gets new rules).
Zero-shot only, the "new" test maps, no "fresh" maps, no LLM call. The candidates are the saved ones made with
"around" (5 runs); the pick uses the rule and maps of `held`: success of the operator within the normal limit on
the validation maps, then the smallest unseen share, then the rule so far. Reported per domain: success of both
versions within the normal limit (and twice the plan's steps), the difference with a 95% interval that
resamples the maps (paired) and the runs of each version, and the share of failures that are loops: not
solved within 300 steps and back in an earlier ground state. It is known that "around" was better in CraftWorld
and worse in Gold Miner on the older maps. All four domains are reported.

## Seventh addendum: the learning curves on the final test maps

Written December 31, 2026, before any learning run on these maps. Nick, 00:07 UTC, on a card: "Move to the final
maps" for the remaining 1M-step learning curves. The queue on the "new" maps was stopped at 00:08 UTC: finished
there were `low` in MiniGrid and CraftWorld (75 curves each), 31 of 75 in Gold Miner, and 4 curves up to 5M.

**Correction, found while preparing this.** In `long_llm/` and `more_llm/` every success after 50,000 steps is
wrong. From there on the environments forget states to save memory, and the starts of the scoring were forgotten
too, because they were entered after the list of states to keep was made. In the case that was traced 0 of 96
starts were right. The Q-values are the same with and without the mistake. The earlier checks compared only the
first 50,000 steps. Now the starts are kept, every score verifies them, and the curve of the traced job equals
the one of a run that forgets nothing. Nothing after 50,000 steps from those folders is used.

- **Maps:** `same_no_feedback.TESTS` ("... fresh"). MiniGrid, CraftWorld, Gold Miner, Dungeon World: 32 maps per size, in 4
  fixed groups of 8 by their seeds (600 to 607, ...), each group learned separately, as the 8 "new" maps were
  learned together. (32 together would leave a learner with one value per ground state a quarter of the steps per
  map.) Dungeon World's large room has three enemy layouts of 32 maps; a group has 8 of each, 24 maps, as before.
  Box World ("three/four/ten fresh 0" to "7") and later Taxi (`taxi_new_maps.HARD`): every map alone, 1M steps per
  map.
- **Seeds:** grid domains: 5 LLM runs x 4 groups x 1 seed, the seed is the number of the group (before: 5 seeds on one
  group). Box World and Taxi: 5 LLM runs x every map x 1 seed, the number of the map modulo 4. No abstraction and
  D2L: the same groups, maps and seeds. GRL, in its own runs: the network of training seed g for group g.
- **Unchanged:** picks (`held_0` to `held_4`, `d2l-held`), one rate per start (`low` 0.01, `scratch` 0.1/250, `warm`
  0.5/50, no abstraction 1), checkpoints, step limits, both success measures.
- **Value of a size:** mean over its groups or maps and the runs; then sizes, then domains.
- **Check only:** the value at 0 steps must match the zero-shot test on the same maps up to random ties.
- **Order:** `low` in all domains; `scratch` and no abstraction; the choice of the shrinking rate on the validation maps
  (fifth addendum, unchanged); `warm`; D2L; then up to 5M steps, CraftWorld first. Office and Taxi join when their
  picks and models exist. If it takes too long, the steps are reduced for all methods alike, not the maps.
- **Known before:** zero-shot scores of some picks on these maps were seen by the session that writes this (see
  `fresh_maps/PLAN.md`); no pick, rate or setting was changed after that.

**Added before their first score (December 31, 00:31 and 00:42 UTC).**

- **New Office** (plants block and cost, c0ce6cc2; picks `held_0` to `held_4` of 1513cc19): 15x12, 18x15 and 21x18 "fresh", 32
  maps each, 4 groups of 8, step limit of the whole task 600 instead of 300 (`task.limit`). LLM and no abstraction;
  D2L has no selection on the new Office yet. The learner now uses the environment's own cost of a step (-0.1,
  and -1.1 for a move onto a plant); in the other domains this is the same -0.1 as before. **Limit:** the rates
  were chosen in the other domains and on the OLD Office, not on the new one. Checked on its validation maps: with rate
  0 the score stays the zero-shot score up to 125,000 steps with a stop, and no abstraction gives the same with
  and without forgetting. Order: after the `low` runs of the other domains, then with them in every later part.
- **D2L with slack** (solver, sizes up to 7, `validation/d2l_slack2_k7`, pick `held`, 0ad9f63d): a column of its own next to
  D2L, same maps, groups, seeds, starts and rates, right after D2L; not in Office. Its zero-shot policy takes the
  transitions it calls good, and learning starts from the mean training values on the same features. So
  the first checkpoint is another policy than its zero-shot score. The first checkpoint is compared with the
  greedy policy of the values, and its own zero-shot score is reported next to the curve.

## Eighth addendum: can larger validation maps choose between "through" and "around"? (exploratory)

Written December 31, 2026, 01:55 UTC, before these scores. **Question:** would the larger validation maps of the fifth
addendum ("... rates new", seeds 800 to 803, 4 maps per size, not in any other set) choose, per domain, the version
of the distances that was better on the old test maps? The current validation maps cannot: the picks of "around"
score about 1.00 there, also in Gold Miner, where they fail on larger maps. **Exploratory:** the result on the old
test maps is known (sixth addendum: "around" better in CraftWorld and MiniGrid, "through" in Gold Miner), so this can
only show whether such a choice would have worked there. Nothing in the main method changes, no pick changes, no
LLM call, and the final maps are not used.

Zero-shot, whole task, normal limit, 5 seeds for ties, the existing picks of both versions, 5 runs, `RATE_MAPS`: CraftWorld
10x10, 12x12, 14x14; MiniGrid 14x14, 18x18; Gold Miner 8x8, 10x10. Dungeon World has no such maps. The version chosen is
the one with the higher mean over sizes and runs. Also shown: the choice per run number (run n of "through" against
run n of "around"; the runs are not related). A choice per operator would need every operator's own starts
on these maps, which exist for none; it is left out.

## Ninth addendum: an extra row in which larger validation maps choose between "through" and "around"

Written December 31, 2026, 03:12 UTC, before any score on the choice maps and before any score of "around" on the final
maps. Decided by Nick (December 31, 03:08 UTC: "Add it as an extra row"). The main method stays "through"; its picks,
rates and learning curves do not change and go first. Zero-shot only, no learning curves, no LLM call.

**Known before, and what this means.** The idea came after the results: the zero-shot scores of both versions on the
old test maps were known (sixth addendum), and the eighth addendum had shown that larger validation maps choose the
better version in three of three domains. The choice maps are as large as the test maps, so this row uses more than
the main method, which sees small maps only. The paper has to say both wherever the row appears.

- **Domains:** MiniGrid, Dungeon World, CraftWorld, Gold Miner, Box World: candidates of the LLM exist for both versions (5
  runs, 3 rounds). Office and Taxi have "through" only; there the row repeats the main row's value, and the table
  says so.
- **Choice maps:** 16 per size, drawn like the final maps, seeds 900 to 915. CraftWorld 10x10, 12x12, 14x14; MiniGrid 14x14,
  18x18; Gold Miner 8x8, 10x10; Dungeon World the large room (its 3 enemy layouts, 16 maps each) and 3 enemies; Box World
  three (seeds 200 to 215), four (220 to 235) and ten (240 to 255). `choice_maps.py check` compares every map, without
  the agent, with all other sets (training, validation, "rates new", "new", "fresh"): none is in another set.
- **Picks:** those of the rule `held` on the small validation maps, for each version. They exist, except for "around" in
  Box World; that one is made now by the same rule on the same validation maps ("eight few").
- **Rule, per run and domain:** run n of "through" against run n of "around" (the runs are not related): the version with
  the higher zero-shot success on the whole task within the normal limit, 5 seeds for ties between actions, mean over
  the maps of a size, then over the sizes, rounded to two decimals. A tie goes to "through".
- **D2L** (greedy, optimal steps): the same rule between its two selections of size 8, one per version, which exist in all
  five domains. **Without a selection for "around":** greedy with sizes 4 to 7, among which the main D2L row
  chooses on the validation maps, and D2L with slack (sizes up to 7). So the "through" side of this D2L comparison
  can differ from the main D2L row. No solver is started for them now.
- **Order:** score the choice maps; commit `choice/choices.json`; only then score on the final maps (the code refuses
  before). Both versions are scored there, whichever is chosen: normal limit and twice the plan. In Box World the code
  has the normal limit only.
- **Reported:** the row "larger maps choose", next to "through" and "around", per domain, with the runs that chose
  "around".

**Correction of a check (no score changes).** The seventh addendum says that the first checkpoint of `low` and `warm` is the
zero-shot score. That holds only if no unseen abstract pair comes up. The zero-shot rule cannot use an unseen pair and
fails in an unseen state; the learner gives it the mean training value and goes on. Found in CraftWorld (run 0, 10x10,
second group: .79 zero-shot, .88 at the first checkpoint; 5 states differ, all with unseen pairs). The check now
compares with the policy that gives unseen pairs the mean value, which must be equal, and prints the zero-shot score next
to it. Both are reported where they differ.

## Tenth addendum: only loop-free candidates reach validation and test; "around" asks the LLM again

Written December 31, 2026, 03:57 UTC, before the calls. Decided by Nick: "Only candidates that have no loops in training
should be passed to test or to validation" (03:41 UTC) and "Ask the LLM again" where a run has none (03:43 UTC; at most 42
Haiku calls, only for "around").

**Known when the rule was set:** the scores of both versions on the old test maps, and those of "through" on the final maps.
Not known: any score of "around" on the final maps, and any score on the choice maps of the ninth addendum.

- **Test:** `same_no_loops.judge` on the training maps, `bad` = 0: in no abstract state does the policy with the highest
  mean values go round a loop that it never leaves, or fail the subtask.
- **State before the calls** (runs of 5 with a loop-free candidate, rounds 1 to 3, `loop_free/test`):

| Domain | operator | "through" | "around" |
|---|---|---|---|
| MiniGrid | pickup, unlock, reach | 1, 0, 0 | 5, 5, 0 |
| Dungeon World | attack_enemy, get_key_in_door | 0, 0 | 5, 4 |
| CraftWorld | pick, go_to | 5, 2 | 5, 5 |
| Gold Miner | get, reach, mine | 1, 5, 0 | 2, 5, 0 |
| Box World | pick_key, unlock | 0, 5 | 5, 5 |

  Complete runs: "through" 2 of 25 (CraftWorld), "around" 14 of 25 (Dungeon World 4, CraftWorld 5, Box World 5).
- **Calls:** rounds 4 to 6 for the 14 cases without one: MiniGrid reach (5 runs), Gold Miner mine (5) and get (runs 1, 2, 3),
  Dungeon World get_key_in_door (run 0). Prompt of `same_no_loops`: goal, scores and example loops of this test over all earlier
  candidates of the run. A case stops at the first round with a loop-free candidate. At most 42 calls, unusable answers
  included. Checked: with the version set to "around", all 14 saved prompts of round 3 come out again. The
  saved rounds are copied to `loop_free/proposals`, not changed. "Through" gets no new rounds.
- **Pick** (both versions in the extra row): of the loop-free candidates the one with the highest success on the small
  validation maps (two decimals), then the fewest abstract states, then the earlier one.
- **A run without a loop-free candidate for one operator has failed:** success 0 on the whole task. The table says how many.
- **Extra row "larger maps choose the distance"** (replaces the picks of the ninth addendum; maps and rule stay): a version
  whose run is not complete cannot be chosen; if neither is complete, the run has failed. As "through" has 2 complete runs,
  this row can differ from "around" in CraftWorld only. Changed picks are scored on the choice maps again.
- **Row "no validation":** loop-free, then the fewest abstract states, then the earlier one.
- **D2L** has one selection per version and no candidates to filter; its rule of the ninth addendum stays.
- **Order:** calls, test, picks, choice maps; commit picks and choices; only then the final maps.
- **Not changed:** the learning curves of the main method ("through", picks `held`) go on. Of their 60 picks 14 are loop-free
  by this test, so they do not follow the new rule. The tables have to say so until Nick decides about them.

**Added December 31, 04:46 UTC, before any score of "around" on the final maps and on the choice maps: a second pick set for
"around", "starts only".** The main rule stays "every training state"; Nick has been asked which of the two should hold and
has not answered. **This test was suggested after looking at the validation results** of the saved candidates, and
after the main rule had left MiniGrid and Gold Miner without a complete run. It is reported as a row of its own.

- **Test:** as the main one, but a loop or failure counts only if the policy can get into it from a state in which the operator
  starts: the starts of its training instances (`grid_domains.Env(...).starts`, matched by state and binding). In
  Box World every state is such a start, so there both tests are the same.
- **Candidates:** rounds 1 to 3 only. Same pick and tie rule, also for "no validation".
- **Result of the test:** every operator has a passing candidate in all 5 runs, so all 25 runs are complete (main rule: 14).
- **Weak spot:** in Gold Miner these starts are few (mine 14 of 50420 states, reach 13, get 28), and in the whole task the
  operator begins elsewhere, after the operators before it. From the 1228 states where the plans of the training data
  begin "mine", 4, 1, 3, 4 and 7 of the 12 candidates per run pass; from the 14 starts all 12 do. The share from the plans'
  starts is saved (`plan_starts`) and reported, but does not decide anything.
- Both pick sets are committed before the final maps, and both are scored there.

**Added December 31, 04:47 UTC, before any score of "around" on the final maps and on the choice maps: a third pick set for
"around", "plan starts".** As "starts only", but a loop or failure counts only if the policy can get into it from a
training state in which the plans of the training data begin the operator (`Train.episodes`; `plan_starts` = 0). This is closer to
the whole task, where an operator begins where the one before it ended. Rounds 1 to 3, same pick and tie rule, also "no
validation". Box World: every state, so all three tests are the same. All 25 runs are complete. It was suggested after the
weak spot above was seen, and after the validation results. The main rule stays "every training state" unless Nick
decides otherwise. The picks of all three sets are committed before the final maps, and all three are scored there.
The LLM calls of this addendum end with the 14 open cases or at 42 calls; then there are no more.

**Changed December 31, 05:31 UTC: "plan starts" is now the main loop rule.** Nick's choice at 05:21 UTC ("Where training plans
begin it", on the card "Choose the states from which a loop counts", as passed on by the project's coordinator). **It was
made after the validation results of the three tests were known** and after the choice maps of CraftWorld had been scored
under the old rule, but **before any score of "around" on the final maps.** No new LLM calls.

- **Main pick set of "around":** "plan starts" (rounds 1 to 3). "Every training state" (rounds 1 to 6) and "starts only" are
  comparisons. All three are scored on the final maps, as planned before.
- **"No validation"** and **"larger maps choose the distance"** use "plan starts" as the filter. The test was therefore also computed
  for the saved "through" candidates, on the training data (`test/through_starts.json`). Complete runs: "around" 25 of 25;
  "through" 5 of 25 (CraftWorld runs 0, 1, 3, 4; Dungeon World run 2). So a real choice exists in these 5 runs only.
- **Also reported:** in failed episodes the way they fail (loop, step limit without a loop, unseen abstract state, failed task)
  and the operator in which they end; not for Box World, whose exact scoring gives the success only.

## Eleventh addendum: the main distance is "around", unless the original papers say otherwise

Written December 31, 2026, 08:17 UTC, before any "around" score on the final maps (none has been computed). Nick, 08:16 UTC: "use around
mainly but we will need to decide later since i need to check if the baselines do the exact same (shortest path
distance) in the original paper".

- **Main:** "around" with the loop filter "plan starts" (tenth addendum). **Comparisons:** "through" and "larger validation maps
  choose". **The final choice depends on Nick's check of the D2L and GRL papers, not on scores.** Opening the scores before that
  check is therefore said openly wherever the main method is named.
- **What the papers say** (arXiv 2101.00692, appendix "From concepts to features"; arXiv 2204.12665, "Relational Abstraction"):
  D2L's feature is Distance(C1, R:C, C2), the shortest chain of R-steps from an object in C1 to one in C2 on which every object
  after the first is in C. So the pool holds distances with and without a condition on the way, and the learner
  selects: the learned policy for Reward uses Distance(at, adjacent:unblocked, reward), that for Delivery
  Distance(C_t, adjacent, C). GRL takes its features from the D2L system.
- **Two differences to our versions.** (1) We give one of the two relations per version, not both. (2) In our "around" only the
  cells on the way must be free and the target may be blocked; in Distance(at, adjacent:unblocked, X) the target must be unblocked
  too.
- **Learning curves:** the part that runs is finished. Then new curves for "around" (main pick set, normalized start, same maps,
  groups, steps, seeds) come before the remaining "through" parts (rate choice, not normalized, 5M). From scratch uses
  the "around" picks; no abstraction does not depend on the distance. The rate .01 is kept; it was chosen with "through" on the
  "rates new" maps.
- **Closed scores** (added before any was computed): the final scores of "around", zero-shot and learning curves, are computed but
  not opened, printed, pushed or reported until Nick has confirmed the main distance.
- **Confirmed by Nick, December 31, 08:26 UTC** (written 08:26 UTC, before any final score of "around" was computed): "show both distances but main
  is around". Main method "around"; "through" is shown next to it in every table and figure, also for the baselines where they
  have both. The scores of "around" are therefore no longer closed once they are computed.
- **D2L for "around"** (written 08:27 UTC, before its final scores): the same choice as for "through" (`d2l-held`): greedy selections
  of sizes 4 to 8 and the exact one of size 8, per operator the one with the highest validation success, then the smaller share of
  unseen states, then the training score. Sizes 4 to 7 come from the saved pool without a solver (`d2l_around.py`). This is
  the D2L row for both distances; the choice by larger maps compares the greedy selections of size 8, as written in the
  ninth addendum. D2L has one selection and no loop filter.
- **Final table:** "around" and "through" under the same rule (plan starts, a run without a complete pick is 0), "through" with
  the old picks (validation only, not filtered for loops: those of its learning curves), the comparison rules, and D2L.
- **Queue:** "around" normalized first; then from scratch and no abstraction; then the remaining parts for both distances.
- **D2L changed (written before its final scores):** its selections for "around", greedy with optimal steps and greedy with slack, sizes 4
  to 8, are made in another thread (branch `claude/project-thread-whdgno`, `results/studies/d2l_runs/around/`). They replace the
  selection described above, which was tried in CraftWorld only and is not used. The D2L rows of the final table and the
  selections for D2L's curves come from there. Here only the greedy selections of size 8 are scored, for the choice by larger
  maps. Office has no candidates for "around" yet.
- **D2L's curves with "around"** (December 31, before any of them): run 0 of `../d2l_runs/around`, greedy and greedy with slack, Box World's only
  selection (`d2l_around.py`, `d2l_around.json` with the source commit). Learning starts from the mean training values on the
  features, so with slack the first checkpoint is not its zero-shot score.
- **D2L with slack is greedy in both columns** (changed before any of its curves): "D2L with slack, greedy" is run 0 of the D2L runs with "around" and the
  selection that is run 0 there with "through" (`validation/d2l_greedy_slack2_tol/through`). It replaces the solver's selection named above
  for "through", because the solver made none for "around". Office is added to D2L's curves for both distances.
- **Office with "around"** (December 31, before its final scores): the LLM's 30 calls were made in another thread (d4444e46: 5 runs, 3 rounds, 120
  candidates). Same loop tests, picks and rows as for the other domains; both distances. Complete runs under "plan starts": "around" 5
  of 5, "through" 3 of 5 (no loop-free `pickup` in runs 2 and 4). No choice by larger maps: Office has no choice maps. Its step limit for the
  whole task is 600; the code of the extra row had 300 for every domain and is corrected (the other five domains have 300, so no
  score changes).
- **Order of the curves changed** (December 31, 16:10 UTC; nothing dropped): "around" normalized, "around" from scratch, no abstraction, then "both" if it becomes the main
  method, D2L "around", "through" from scratch, D2L "through"; last the starts that are not normalized, the rate check, and 5M steps for
  the main method and no abstraction only.
