# Sample efficiency, training in stages, and transfer

Written Dec 30, 2026, before any run or LLM call. Asked by Nick ("Are we testing sample efficiency",
"What changes would we have to do to make it online"; "not just generalization but transfer"). Status: Nick, Dec 30, 16:07 UTC:
"Then proceed". Step 0 is running; the LLM steps wait until he has seen the kept states.

**Why.** Our main runs use 5.0M (Gold Miner) and 13.0M (CraftWorld) training steps, GRL's .15M to .45M,
so they compare success on larger maps, not sample efficiency. With 10 times the episodes GRL's
zero-shot success stays at 0 to .01, but no study gives every method the same number of steps.

**Questions.**

1. How many environment steps does each method need for zero-shot success on larger maps?
2. Does training in stages from small to large maps, where the abstraction found so far starts the
   Q-values, need fewer steps than sampling all training maps at once?
3. **Transfer:** does what was learned on the small maps make *learning* on a new map or a new task faster than
   learning there from nothing, and does learning on keep what transferred?

Questions 1 and 2 measure generalization: the trained policy acts on a new map and does not learn. Question 3
measures learning there.

## Setting

Gold Miner (3 operators) and CraftWorld (2), version "through", whole task, zero-shot.

| | Gold Miner | CraftWorld |
|---|---|---|
| Training | 3x3 to 4x4, the 14 maps used so far | 4x4 to 6x6, the maps of both operators together |
| Validation | 6x6, seeds 100 to 103 | 8x8, seeds 100 to 103 |
| Test, 8 maps per size | 8x8, 10x10, 12x12, seeds 300 to 307 | 10x10, 12x12, 14x14, seeds 300 to 307 |

New test seeds, because 200 to 207 have been used for two studies.

**Budgets.** B = 100k, 300k, 1M and 3M environment steps for the whole task, all operators together. Every
step counts: training, sampling features, validation. Five runs per method and budget, each with its
own data seed (and LLM run). Runs of different budgets share nothing.

## Methods

| Method | Training steps | Validation |
|---|---|---|
| **Fixed** | all training maps at once, optimistic Q-values, then 3 LLM rounds on that log | 10% of B |
| **Staged** | 3 stages, small to large, one LLM round at most per stage (below) | 10% of B |
| **D2L** | the logs of Fixed; candidates are greedy at feature sizes 4 to 8 | 10% of B |
| **GRL**, operators and whole | 3 stages with the authors' code, cut by steps instead of episodes | none; all of B trains |
| **Direct** | no abstraction: Q-learning on ground states with the planner, on the test maps themselves, B steps per size | none |

Direct shows whether training on small maps pays at all. It gets B for every test size, more than
the others. The saved full-budget candidates are scored on the new test maps as a reference line;
they were collected in the old way, so they are not part of any claim.

**Staged.** For each stage: (1) act on its maps for .3 B steps with ground Q-learning; a ground state
seen for the first time starts from the abstract Q-values, or optimistic if there is no abstraction yet
or its abstract state is new or unsafe; (2) sweep the log of all stages until nothing changes and keep
the trusted states; (3) score all earlier candidates again on them; (4) ask the LLM for 4 more, unless a
candidate is safe and meets no new abstract state in this stage; (5) compute the abstract Q-values of
the best candidate by the rule so far. Fixed always uses its 3 calls per operator, so Staged never
gets more.

Details fixed before the first call (`sample_stages.py`): a stage is one number of cells (Gold Miner 3x3; 3x4 and 4x3; 4x4.
CraftWorld 4x4; 5x5; 6x6), each with the same number of steps. "Best candidate" is over all candidates that work, safe or not.
An abstract action that never occurred in a known abstract state also starts optimistic. If no kept state lies on the
stage's maps, the LLM is asked. The first prompt has no share of new abstract states, since there is one map size. The final pick
is that of Fixed: the 12 candidates scored on the data of all stages, the same validation maps, seeds and steps.

## Transfer

Source: each method trained with B = 1M (for ours the better of Fixed and Staged in question 2, chosen on the
validation maps). Target: 300k more steps on the target maps, scored at 0, 1k, 2k, 5k, 10k, 20k, 50k, 100k, 200k, 300k.

| Target | What is new |
|---|---|
| Larger maps: the test maps above, one learner per size | the size |
| **New task: CraftWorld `make_bread`**, 8x8 and 10x10, 8 maps each (seeds 300 to 307) | carry the axe to the wheat instead of the hammer to the sticks. Same operators (pick, go_to), but the axe lets the agent through trees, which changes the best paths |
| **New task: MiniGrid `unlock_pickup`** (added Dec 30, Nick), 1 and 3 extra objects, 8 maps each (seeds 300 to 307) | pick up an object behind the locked door. Training (`door_key`): walk to the goal behind it |

The new task is the main target, larger maps are the second. Nothing is trained, asked or picked on the new
tasks. Gold Miner has no second task, so its transfer is to size only. MiniGrid is only in the transfer study: its
source data are 1M steps on the maps of `door_key` (9/10 training, validation on "10x10 few").

`unlock_pickup` needs the operator `drop` (the key has to be put down first), which training does not have, so
every method learns it from nothing. It fails if the key is put down next to the door: there it can block the way.
Chosen over `key_corridor`, whose other doors no training map has and our simulator does not support.

| Learner on the target | Abstraction | Starting Q-values | Table |
|---|---|---|---|
| **Main** | trained | trained | ground |
| Abstract (few-shot so far) | trained | trained | abstract |
| Abstraction only | trained | none (one value for all) | abstract |
| No learning | trained | trained | - |
| Scratch (Direct above) | none | optimistic | ground |
| D2L | its own | its own | ground |
| GRL, trained and with a new network | its features | its network, or untrained | ground |

Ground tables learn with rate 1 (the domains are deterministic), abstract tables with .1 / (1 + n / 50), n the updates of the
pair (results/studies/learning_rate, branch same-facts-runs; chosen without our test maps), epsilon .1 for all;
GRL keeps its settings. A ground state in an abstract state that training never saw starts optimistic. "Abstraction
only" against "Abstract" shows whether the abstraction or the values transfer.

Changed on Dec 30, 20:01 UTC, before any transfer run (Nick: "So normalize the values but keep order the same"): on abstract tables,
carried-over values start lower by each operator's largest value and learn with rate .01; learning from nothing uses .1 / (1 + n / 250).
Both were chosen on the validation maps in the study of the learning rate.

**Known before.** So far learning on the new map *lowers* success. In `validation/test` and `validation/split`:

| Mean success | Start | After 5k or 10k steps | End (50k or 100k) |
|---|---|---|---|
| Gold Miner 8x8, abstract table | .81 | .22 | .35 |
| Gold Miner 8x8, ground table (one seed) | .81 | .62 | .54 |
| CraftWorld 10x10, abstract table | .74 | .26 | .52 |
| CraftWorld 10x10, ground table (one seed) | .70 | .57 | .63 |

No scratch learner was run on these maps, so it is not known whether these curves are above learning from nothing.

**Test maps changed before any score (Dec 30, 22:10 UTC).** Nick asked for more test maps. Fixed, Staged and every other method
are tested on the "fresh" sets of `same_no_feedback.TESTS` (seeds from 600, 32 maps per size, 3 starts each) in place of seeds
300 to 307 with 8 maps. No method was run on either. Intervals resample runs and maps. Code: `sample_test.py`. The picks are
those of the validation maps, made before. Main measure: within the normal step limit (`no_feedback/FINAL_TEST.md`).

## What changes for every method, so that no step is free

- **One log for all operators.** So far each operator had its own collection and the steps of the others
  were thrown away.
- **One more sentence in CraftWorld's and MiniGrid's prompt** (Nick, Dec 30): "The test may also use another tool and another
  target object, so features must not name the tool or the target." The new task uses the axe and wheat, and
  23 of the 60 saved go_to candidates name the hammer or the sticks. At 1M steps the LLM is also asked without
  it. Gold Miner has no second task, so its prompt does not have the sentence.
- **The abstraction in the prompt** ("already found by selecting among the domain's own predicates") was
  refined on the full data. It is refined again on the data of each budget (for Staged, of each stage).
  Its last step asks for the same thing as the check of the LLM's candidates, a shared optimal abstract action
  (Nick, Dec 30: "Use the same check for refine"). Before, it also asked for equal Q-values of that action.
  Nothing learns on the refined abstraction, so this has no effect on convergence. All 115 were computed again
  before any LLM call; the median number of abstract states changes most for get at 100k steps (618 to 350).
  The prompt names only the map sizes seen so far. D2L's features are generated again too.
- **Validation without the exact solver.** The pick used "within twice the fewest steps", which needs the
  solver. Here: the share of starts finished within the domain's step limit, ties by fewer steps, then the
  rule so far. Candidates take turns, one start each, until 10% of B is spent; safe ones only, if
  there are any. An episode is the whole task from a reset, since a later operator starts where the earlier
  ones end; the operators take turns, and the others act with their best candidate so far. A trial
  stops when a state comes back without a choice in between (a loop; the domains are deterministic). The test measure keeps "twice the fewest steps".
- **Keep rule.** States with an untried action within 3 steps are left out. If fewer than 50 states of an
  operator are left, the distance goes to 2, 1, then 0. The same for Fixed, Staged and D2L; how often this
  happens is reported. If none are left at 0, the run counts as 0 at that budget.
- Predicate and action names are given to every method and cost nothing.

## Measures and bars

Success on the whole task, 100 starts per size, five seeds for ties, mean over the three sizes. Intervals
resample the runs within each domain and budget; if one includes 0, the text says so. Curves are
drawn over total steps, with LLM calls per run in a separate column.

1. **Fewer steps are enough:** Fixed at 1M is at most .05 below Fixed at 3M in both domains.
2. **More sample efficient than the others:** the mean over the four budgets is at least .10 above GRL (the better
   of its two versions), D2L and Direct, each, in both domains. A win over GRL alone is not a claim: it may
   fail for reasons that have nothing to do with samples.
3. **Stages help:** Staged minus Fixed is at least +.10 on average over 100k and 300k, and at least -.05 at 3M,
   mean of the two domains.

4. **Positive transfer to larger maps:** the mean of Main's curve over the 300k target steps (log scale, from 1k) is at least .10
   above Scratch, in both domains.
5. **No harm:** Main after 300k steps is at most .05 below No learning, in both domains. If this fails, the text says that
   the policy generalizes but learning on does not help.
6. **Positive transfer to a new task:** as 4, on `make_bread`.

For transfer also: the jump at the start, steps to .9, the lowest point, the end, and the same curves with the 1M source
steps added (after how many target sizes training on the small maps has paid for itself).

Also reported: states kept, share of kept states with the right optimal actions (exact solver, for
the report only), safe share, candidate picked, LLM calls used, steps spent on validation.

If 3 fails because Staged keeps fewer states (the jumpstarted agent tries fewer actions), one variant may be
tried after the result, marked exploratory: optimistic values for every untried action.

## Order and cost

0. **No LLM.** Code and tests; collect the logs of Fixed at every budget and report the kept states. *Stop and
   show Nick:* if 100k keeps almost nothing, the budgets change here, before any success is seen.
1. **LLM, Fixed:** 5 operators x 3 rounds x 5 runs x 4 budgets = 300 Haiku calls.
   Without the added sentence: CraftWorld at 1M, 2 operators x 3 rounds x 5 runs = 30 calls more.
   MiniGrid at 1M: 3 x 3 x 5 = 45 calls. Nick approved these 375 calls on Dec 30.
2. **LLM, Staged:** at most 300 calls. Nick, Dec 30, 19:55 UTC: "Actually do the larger test with 300 calls" (all four
   budgets; a minute earlier he had chosen 100k and 300k only).
3. D2L, GRL (2 domains x 2 versions x 4 budgets x 5 seeds = 80 runs), Direct. Then all test scores at once.
4. Transfer, from the saved 1M runs. No LLM call.

From earlier runs on this machine: 60 calls took 23 minutes with 4 workers and cost $0.65 at list price,
so 675 take about 4.5 hours and $7. GRL needs about .7 hours per run at 3M steps, so about 20 core-hours in all.
D2L's time at small budgets and the time of the transfer runs are not known; step 0 measures them.

## Code

- `grid_sampled.collect`: maps of one stage, starting Q-values, one log for all operators, kept between calls.
- `sample_llm.py` (written): the prompt, loop and scores of `same_prompt` on the data and refined abstraction of one budget.
- `sample_stages.py` (written): the method Staged; `run_stages.sh` runs it.
- `sample_validate.py` (written): the validation described above, counting its steps.
- `grl_authors.run`: a stage ends after a number of steps.
- `grid_domains`: the `make_bread` maps and planner (the domain has the task; the grid study has only `build_house`).
- `grid_task.learn`: scoring at chosen steps; a ground table per operator with given starting values.
- New: `sample_efficiency.py` (the methods and budgets) and its table. The old paths stay as they are, so the saved
  results can still be made.

## Limits, known before

Two domains, both deterministic. One new task, in one domain, with the same operators. The planner and its operators are given to every method except GRL's whole-task
version. Five runs. The validation maps have been looked at before. LLM tokens have no price in steps.
