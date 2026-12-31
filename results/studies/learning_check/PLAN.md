# A learning check on the training maps: plan only

Written December 31, 2026, 19:43 UTC. **Nothing here is started or applied.** Nick has not been asked yet.

**To be said openly:** the idea came after the learning curves on the final maps had been seen, where learning hurts in most domains with "around". A rule chosen now and tested on the same final
maps would be tuned to them. So a changed pick rule needs either new final maps for every method, or a clear note that the curves were known.

## The check

A loop-free candidate must also survive learning, not only be good zero-shot. One operator at a time, on its training maps only.

- **Learner:** that of the curves (Q-learning on the abstract state-action pairs, normalized start, rate .01, epsilon as there), unchanged.
- **Episodes:** from the states in which the training plans begin the operator, until it ends or 300 steps are over.
- **Steps and seeds:** 5,000 steps, seeds 0, 1, 2. The collapses in Box World and Gold Miner that were traced happened within this time.
- **Measure:** the share of these start states from which the greedy policy ends the operator with success, before and after learning.
- **Threshold, fixed now:** passes if the mean over the seeds after learning is at least .95 of the value before.
- **Place in the rule:** loop-free by "plan starts", then this check, then validation success, fewest abstract states, the earlier one. If no candidate of a run passes, the check is skipped for that
  operator and the run is marked, so that it cannot turn a complete run into a failed one.
- **For all methods alike:** D2L's selections of sizes 4 to 8 and GRL's settings get the same check, or the paper says that only ours has it.

## What it would change

Known without running it, from `../learning_rate/last_step.py` (a cheaper test of one cause): 5 of the 30 "around" runs have a pick that labels the last step wrongly, and every one of these runs
has other loop-free candidates with validation success 1.00 that do not:

| Run | operator | loop-free candidates without the mistake |
|---|---|---|
| Box World 0 | unlock | 11 of 12 |
| Box World 4 | pick_key | 8 of 11 |
| Office 0 | deliver | 5 of 8 |
| Office 3 | pickup | 6 of 7 |
| Office 4 | deliver | 8 of 10 |

How many picks the learning check itself would change is not known; it may be more (Gold Miner, MiniGrid, CraftWorld also drop, for another reason) or it may miss them, because the training maps
are small. Finding out costs about 1 to 2 hours with 2 jobs (70 operators and runs x up to 12 candidates x 3 seeds x 5,000 steps), and uses no final map.

## What would have to be run again

- The changed runs only: larger validation maps, final zero-shot, curves (normalized, from scratch). Box World takes minutes, Office about 1.5 hours per start with 14 jobs.
- With new final maps: every method again, zero-shot and curves. That is the whole present queue, about 3 days, plus GRL.

## Suggestion

First only measure, on the training maps, how many picks would change. Then decide between (a) leaving the rule and reporting the diagnosis as a limit of the method, and (b) the check for all methods
with new final maps. A third way without a new rule: tell the LLM in the prompt that the target may be gone after the last step. That needs new LLM calls and has the same problem of
having seen the curves.
