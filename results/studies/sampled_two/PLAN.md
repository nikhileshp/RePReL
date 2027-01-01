# Ours in Taxi and Box World from sampled transitions

Written January 1, 2027, before any LLM call. Nick, 11:20 UTC, on the offer to rerun these two domains from samples, about 60 calls: "We can do that".

**Why.** The Method says that the training data come from acting and resetting, with Q-values learned from them. Five domains do that (`grid_sampled`). In
Taxi and Box World Refine, the feedback, the scores and the starting values used every state and exact Q-values.

**Data** (`same_sampled.py`), the rules of `grid_sampled.py`: N = 1,000,000 steps, as in the other five domains, seed 0, on the same 4 training maps.
An episode starts with a normal reset; the planner picks the operator; epsilon 0.1, alpha 1, untried actions start at 11, ties at random; the episode
ends with the task, a failed operator or the task's step limit (200). Then Q-learning sweeps over the logged transitions. Kept: states in which every
applicable action was tried and from which no state within 3 steps has an untried action or no logged path to the operator's end. Two differences
between `sampled_q.py` and `grid_sampled.py` were removed: an operator that fails now ends the episode, and the logged path is required.

| Operator | All states | Visited | Kept | Share of visited | Optimal actions as with exact Q |
|---|---|---|---|---|---|
| Taxi pickup | 22,272 | 11,110 | 10,981 | 98.8% | 100% |
| Taxi drop | 7,424 | 3,712 | 3,712 | 100% | 100% |
| Box World pick_key | 8,208 | 4,240 | 4,223 | 99.6% | 100% |
| Box World unlock | 264 | 264 | 264 | 100% | 100% |

"All states" also counts those in which the planner never starts or runs the operator, so about half of them cannot be visited. Share of visited states
kept with other N (Taxi pickup, the hardest): 100k 33%, 250k 90%, 500k 97%, 1M 99%. Learned Q-values of kept states equal the exact ones except with
100k steps in Taxi pickup (0.08% of the states have other optimal actions).

**What uses the samples:** Refine and Prune, the feedback to the LLM, the candidates' scores, the loop test, and the starting values of the policy. The
exact solver only scores. Refine and Prune find the same abstractions as with exact data (4,223 instead of 4,240 abstract states for pick_key).

**Calls.** 4 operators x 5 runs x 3 rounds = 60 Haiku calls, at most 60 in total, repeats of unusable answers included. Distance "around"; Taxi is the same for both.
Prompt as in the main table, except "checked against learned Q-values" (the words of the other five domains) in place of "checked against exact Q*".

**Pick and test:** those of `../main/PLAN.md`: no loop from any (kept) training state, then validation success, then fewest abstract states; final maps, whole
task. The saved results stay as they are and are marked old only when the new ones are in.

**Main number:** ours from samples next to ours from exact data, both domains, as they come out. No threshold: the new numbers replace the old ones either way.

**Known before the calls** (no LLM, `check/`): with the samples, all 720 saved abstractions (ours, no feedback, LESR-style) keep their number of abstract states, and the
picks of every column and run, the LLM's policies included, stay the same under both pick rules. So the new answers can differ from the saved ones mostly by chance.

**Other columns** (first 4 candidates, no feedback, LESR-style, the LLM writes the policy): `run.sh score` also scores their saved answers with the
samples, without calls. What stays from the exact data is the feedback that the LLM read then. Asking again would cost 40 (no feedback), 40 (LESR-style) and
60 (policy) calls. D2L would need its solver again on the samples, no calls. None of this is started.
