# The LLM writes the policy, against ours

Whole task, zero-shot, fresh larger maps, mean of 5 runs; same model, operators, facts, number of candidates, validation maps, pick rule, test maps
and seeds (PLAN.md). Ours: abstraction with pi* feedback and Q-values learned from the sampled data. Second table: 60 policies per operator (5
runs x 12); "reach the end from every training state" counts policies.

| Domain | LLM writes the policy | Ours | Difference |
|---|---|---|---|
| goldminer | 1.00 | 0.96 | +0.04 [+0.00, +0.08] |
| craftworld | 0.99 | 0.98 | +0.01 [-0.00, +0.02] |
| minigrid | 0.93 | 0.92 | +0.02 [-0.01, +0.06] |
| dungeon | 0.95 | 0.84 | +0.10 [+0.04, +0.18] |
| office | 1.00 | 0.97 | +0.02 [-0.00, +0.06] |
| taxi | 1.00 | 0.95 | +0.05 [+0.00, +0.10] |
| boxworld | 0.90 | 0.94 | -0.05 [-0.22, +0.08] |

Policy minus ours, mean over domains: +0.027 [-0.001, +0.052]

| Operator | Policies that run | Reach the end from every training state | Best success on the validation maps, mean of 5 runs |
|---|---|---|---|
| goldminer get | 60 of 60 | 0 | 1.00 |
| goldminer reach | 60 of 60 | 49 | 1.00 |
| goldminer mine | 60 of 60 | 0 | 1.00 |
| craftworld pick | 60 of 60 | 33 | 1.00 |
| craftworld go_to | 60 of 60 | 30 | 1.00 |
| minigrid pickup | 60 of 60 | 11 | 0.96 |
| minigrid unlock | 60 of 60 | 3 | 0.98 |
| minigrid reach | 56 of 60 | 0 | 0.94 |
| dungeon attack_enemy | 60 of 60 | 26 | 1.00 |
| dungeon get_key_in_door | 60 of 60 | 27 | 1.00 |
| office pickup | 60 of 60 | 27 | 1.00 |
| office deliver | 60 of 60 | 33 | 1.00 |
| taxi pickup | 60 of 60 | 54 | 1.00 |
| taxi drop | 60 of 60 | 60 | 1.00 |
| boxworld pick_key | 60 of 60 | 0 | 1.00 |
| boxworld unlock | 60 of 60 | 34 | 0.96 |
