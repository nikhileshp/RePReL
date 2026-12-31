# "No loops" as the test and as the feedback

Written Dec 30, 2026, 21:45 UTC, before any LLM call and before any score of these calls. Nick, 21:29 UTC: "I would
like to do two more sets of experiments. Relaxing to give feedback about no loops and testing for loops in abstract
states and also show safety vs episode reward".

## Experiment 1: relaxed test and feedback

| | Loop so far (pi*) | Relaxed (no loops) |
|---|---|---|
| Test of a candidate | every abstract state has an abstract action that is optimal in all its states | the policy reaches the end from every training state: no loop, no wrong end |
| Goal told to the LLM | some abstract action is optimal in all states of every abstract state | the agent ends the subtask from every training state without loops; the way need not be the shortest |
| Score and rank of earlier candidates | share of training states without a shared optimal action | share of training states from which the policy can loop or fail |
| Counterexamples | pairs of merged states without a shared optimal action | loops of the policy (at most 3, up to 4 states each), then actions that make the operator fail |

The policy takes in every abstract state the action with the highest mean Q-value on the training data. A loop means that
the agent comes back to the same GROUND state and never gets out. It is counted for the abstract states it passes through. Coming back to
the same abstract state is no error: "one step closer" stays in one abstract state all the way. The test uses only the
training data, no new steps in the environment. Loops of an abstraction's policy as counterexamples are not new
(Drexler et al., arXiv 2612.08961). What we test is whether they are better feedback for an LLM than pi*.

**Difference from `loop_feedback`:** there one loop was ADDED to the pi* prompt, which still asked for optimal actions
(no gain). Here the pi* goal, scores and counterexamples are replaced.

**Runs.** 16 operators in seven domains, version "through", 5 runs. Round 1 is the saved one, as on every side. Rounds
2 and 3 are asked again: 160 Haiku calls at most, repeats included.

**Main measure.** Whole task, zero-shot, on the fresh larger maps of `no_feedback/PLAN.md`: relaxed feedback with the
relaxed test, minus pi* feedback with the pi* test (the test comes first in the pick, then success on the validation
maps). **The relaxed version is better** if the mean gains at least .05 and its 95% interval is above 0. It is **as good**
if the interval is above -.05. Otherwise nothing is claimed.

**Also:** all six pairs of feedback (none, pi*, no loops) and test (pi*, no loops), which separates the two changes;
per candidate of rounds 2 and 3, success, loops, wrong ends and episode reward on the validation maps, and how many pass
each test.

**Known before the runs.** On the saved candidates, the share of training states solved by the policy predicts success on
the validation maps better than pi* (rank correlation .72 against .38), found after looking. So a better PICK is likely; whether
the FEEDBACK is better is open. pi* with the validation pick is already near .9 on the whole task, so a gain of .05 may be
impossible in Taxi, Office, Gold Miner and Box World.

## Experiment 2: safety and episode reward

No LLM call. `same_measures`: every candidate's reward per episode on the validation maps, one operator alone: -.1 per
step (as the environment gives it), +11 at the end, -11 if the operator fails, no discount. Figure: for every round, the
share of unsafe training states (pi*), the share from which the policy loops or fails, and the episode reward; and every
candidate as a point, safety against reward. Correlations are taken within an operator.

## Change before the calls (Dec 30, 22:00 UTC; no call of this experiment made)

At first every return to the same ground state counted as a loop. But the policy draws at random among ground actions that
share an abstract action, and a draw often ends such a loop: in MiniGrid's `unlock` 55% of the training states could
"loop", while .97 of the validation runs reached the end. Now only loops that no draw ever leaves count. On the saved
candidates (rank correlation with the reward on the validation maps, within an operator, 16 operators): pi* -.36, every loop
-.52, loops that are never left -.65. Chosen on these saved candidates, so the correlation of the new candidates is the
fair number. Also reported: the chance of not reaching the end within twice the fewest steps (-.71).

**Dec 30, 22:45 UTC, before any score on the fresh maps:** pick rule and measure are those of `no_feedback/FINAL_TEST.md`. The picks no
longer prefer safe candidates; picking with the pi* test or the no loops test first is reported as extra columns.
