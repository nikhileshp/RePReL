# Result: showing the cause of a loop does not help (December 31, 2026)

By the rule of PLAN.md. 20 of 20 calls, 80 candidates, no crash.

| Rounds 2 and 3, good candidates of 40 (at least .98 on validation) | attack_enemy | runs with a good one | get_key_in_door |
|---|---|---|---|
| no feedback | 23 | 5 | 25 |
| pi* feedback | 13 | 5 | 26 |
| no loops | 10 | 2 | 20 |
| no loops and its cause | **4** | **1** | 25 |

Whole task, fresh maps: .72 (runs .84, .84, .25, .84, .84), against .73 with no loops, .84 pi*, .83 no feedback. In four runs both picks come from round 1.

**Looked at afterwards.** The prompt shows the loops of the best candidate that has any. In runs 0, 1 and 4 that is a good round 1 candidate, which already
knows about the other enemies; its few loops have another cause, and so the state with the striking enemy is never shown. The new candidates then
are small (median 9 abstract states) and drop that feature. The state was shown in round 3 of runs 2 and 3: run 3 then has 4 of 4 good, run 2 has 0 of 4.
So the content of the cause is tested in two answers only; the feedback as designed fails.
