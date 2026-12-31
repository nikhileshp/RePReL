# Adapted LESR: LESR's feedback in our loop, against ours

Whole task, zero-shot, fresh larger maps, mean of 5 runs, 12 candidates, the same pick on the validation maps. The two sides differ only in the goal and
feedback in the prompt (PLAN.md). This is not the original LESR.

| Domain | Ours | LESR's feedback in our loop |
|---|---|---|
| goldminer | 0.96 | 0.95 |
| craftworld | 0.98 | 0.98 |
| minigrid | 0.92 | 0.91 |
| dungeon | 0.84 | 0.83 |
| office | 0.97 | 0.98 |
| taxi | 0.95 | 0.98 |
| boxworld | 0.94 | 0.96 |

Ours minus lesr: -0.001 [-0.021, +0.017]

Adapted LESR minus no feedback: +.029 [-.001, +.068].

Candidates of rounds 2 and 3 on the validation maps, all operators (a crash counts as 0, good = at least .98):

| Feedback | mean success | good |
|---|---|---|
| none | .869 | 375 of 640 |
| pi* | .876 | 354 of 639 |
| no loops | .877 | 379 of 640 |
| LESR's | .884 | 407 of 640 |
