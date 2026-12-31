# Why "no loops" feedback is worse in Dungeon World

Asked by Nick, Dec 31, 03:14 UTC. Found after seeing the scores, so this explains them and is not a planned test. No LLM call. `diagnose.py` (run from the
repository with the sampled data) wrote `candidates.json`: feedback, run, candidate, whether its abstract state decides if another
agitated enemy is next to the agent, validation success, share of training states that can loop or fail, the actions in the shown loops, the last two after
adding the feature, abstract states before and after.

**1. One run and one operator make the whole difference.** Four of five runs score as with pi* feedback (about .88 / .81 on the two sets). Run 2 scores .37 /
.23: its best `attack_enemy` reaches .825 on the validation maps, all other picks at least .99. In run 2 all four candidates of round 1
crash, so the pick has to come from rounds 2 and 3, and none of these 8 candidates is good. The other runs mostly fall back on round 1.

**2. The candidates did get worse.** `attack_enemy`, good = over .98 on the validation maps:

| | good | know whether another enemy is about to strike | abstract states, median |
|---|---|---|---|
| round 1 (16 that run) | 11 | 9 | 27 |
| rounds 2-3, no feedback | 22 of 40 | 25 | 20 / 56 |
| rounds 2-3, pi* feedback | 13 of 40 | 14 | 24 / 16 |
| rounds 2-3, no loops feedback | 10 of 40 | 10 | 10 / 19 |

**3. The missing information.** 51 of the 58 candidates that know whether ANOTHER agitated enemy is next to the agent are good, 5 of the 78 others. In
2.7% of the training states such an enemy strikes at the end of the step, and `defend` is best or turning to E is deadly. Without the feature these states share
an abstract state with the calm ones, the mean Q-value of `defend` comes out highest, and the agent defends forever in the calm states. Every shown loop of a
bad candidate with "no loops" feedback is such a one-step loop with `defend`.

**4. Check.** The feature alone added to the 73 candidates of all sides that lack it and are bad: 62 become good, mean validation success .67 -> .97. For no
loops 24 of 30; in run 2, 3 of 8 reach .99, 3 more .975.

**5. Why the feedback does not repair it.** It shows the calm state in which the agent defends forever, not the rare state that raises the value of
`defend`. The goal "as few abstract states as possible" stands in both prompts, and after no loops feedback the candidates of round 2 are the smallest.

Not known: whether better counterexamples (the loop state together with the state that makes `defend` look good) or more rounds repair it. With no loops
feedback good candidates go from 3 of 20 in round 2 to 7 of 20 in round 3, but stay at 0 in runs 0, 1 and 2.
