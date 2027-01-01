# "Through" with the loop rule that Nick chose on December 31 (05:21 UTC)

A loop or a failure counts only from training states in which a training plan begins the subtask. Only candidates without one reach the validation
maps; ties there go to the fewest abstract states. A run with an operator without such a candidate has failed (0). Candidates: rounds 1 to 3 with
pi* feedback, distance "through", final maps, 5 runs. No LLM calls. `python -m reprel.rddl.same_no_loops plans`. Set after the scores of the current
pick were known. Taxi uses every training state, the stricter test.

| Domain | current pick | complete runs | loop-free from plan starts | same runs, current pick |
|---|---|---|---|---|
| goldminer | 0.962 | 0/5 | 0.000 |  |
| craftworld | 0.978 | 4/5 | 0.747 | 0.933 against 0.979 |
| minigrid | 0.918 | 0/5 | 0.000 |  |
| dungeon | 0.844 | 1/5 | 0.000 | 0.000 against 0.843 |
| office | 0.974 | 3/5 | 0.600 | 1.000 against 1.000 |
| taxi | 0.954 | 5/5 | 0.980 | 0.980 against 0.954 |
| boxworld | 0.941 | 0/5 | 0.000 |  |
| mean | 0.939 |  | 0.332 |  |

**Why Dungeon World's complete run gets 0.** For get_key_in_door, run 2, only r1c2 has no loop from the plan starts, but on the validation maps it
meets 86% unseen abstract states and never succeeds. The filter removed six candidates of the same run that succeed in 99% of the validation episodes and
get stuck from 2% to 5% of the plan starts. So a test on the training data does not see new abstract states on larger maps, and a filter that
allows no loop at all removes good candidates.
