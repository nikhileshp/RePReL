# One pick rule and one measure for every method on the fresh maps

Fixed Dec 30, about 22:35 UTC, before anyone had looked at a score of our method on the fresh maps (`same_no_feedback.TESTS`). A scoring run of it and of D2L had been started at 21:44 UTC for the few-shot study; it was stopped at about 22:38 and its files were not opened. Already seen there:
greedy D2L with slack (picked by the rule below, scored by the second measure) and GRL (second measure). Reason: tables used two
picks and two measures.

**Pick, per operator and run:** the candidate with the highest success on the validation maps within the **normal step limit**,
rounded to two decimals; ties by the smaller share of episodes that stop at an unseen abstract state, then the method's own
training score. No candidate is left out for being unsafe. For our method these are the picks "held_0" to "held_4" of
`results/studies/learning_rate/picks`, fixed at 933a2a96; for D2L "d2l-held" there, for both D2L versions with slack "held".
Same validation maps and starts for all. GRL has nothing to pick (its settings are the authors').
Why this one: the normal limit needs no solver, while "twice the fewest steps" does, and a rule of our method may not use one.

**Main measure:** share of starts from which the whole task is completed within the normal step limit: 300 steps in the five grid
domains (`grid_task.HORIZON`; the longest plan on the fresh maps is 100 steps), `Task.horizon` in Taxi and Box World.
**Second measure**, grid domains only: within twice the plan's steps. Both are saved for every map, run and seed
(`same_no_feedback.per_map`; the key of the second ends in "|twice"). Zero-shot, seeds and starts as before.
Mean over sizes per domain, then over domains; intervals from `same_no_feedback.both`.

**Known when this was fixed:** on the earlier maps the other pick rule gives greedy D2L with slack .77 in place of .71 in MiniGrid and
D2L with the solver .05 in place of .24 in Box World. In our method the two rules differ in 12 of 80 picks.

**Comparisons of the feedback** (no_feedback, no_loops, LESR, LLM policy) use the same rule for every side. The picks "safe
candidates first" (`*`) and "no loops first" (`+`) are extra rows that compare the tests.
