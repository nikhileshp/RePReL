# GRL's learning setting and feature size, chosen on the validation maps

Distances through obstacles.

## For zero-shot

Fixed before the first score. Every network learns on the training maps only and is frozen on the validation maps. The score is the success within the task's step limit, mean over seeds 0 to 2; ties (to two decimals) are broken by the success of the frozen network on the training maps, then by the smaller size, and between the settings by g10. First the setting at size 5, then the size (4 to 7) with that setting; one choice per domain and learner.

Added before any validation score of a per-operator learner existed: these learners have a third setting, "goal", in which a failure ends the episode and costs 250, a full episode. Most of their failures are broken preconditions of the operator, which exist only because we split the task; the authors' tasks have nothing like them, and the waiting steps made up most of the learning.

Each entry is the success on the validation maps / on the training maps. **Bold** is the choice.

| Domain | Learner | discount 1.0, rate 0.8, size 5 | discount 0.9, rate 0.05, size 5 | discount 1.0, rate 0.8, a failure ends the episode, size 5 | size 4 | size 6 | size 7 | Chosen |
|---|---|---|---|---|---|---|---|---|
| boxworld | operators | 0.00 / 0.02 | 0.00 / 0.02 | 0.00 / 0.03 | 0.00 / 0.00 | **0.03 / 0.08** | 0.02 / 0.20 | goal, size 6 |
| boxworld | whole | **0.01 / 0.02** | 0.00 / 0.02 | - | 0.00 / 0.00 | 0.00 / 0.03 | 0.01 / 0.02 | g10, size 5 |
| craftworld | operators | 0.01 / 0.08 | 0.01 / 0.06 | 0.04 / 0.30 | 0.02 / 0.12 | **0.06 / 0.32** | 0.02 / 0.21 | goal, size 6 |
| craftworld | whole | 0.01 / 0.30 | **0.03 / 0.09** | - | 0.02 / 0.07 | 0.00 / 0.04 | 0.02 / 0.15 | g09, size 5 |
| dungeon | operators | 0.00 / 0.01 | 0.00 / 0.00 | 0.00 / 0.09 | 0.00 / 0.05 | 0.00 / 0.01 | **0.00 / 0.16** | goal, size 7 |
| dungeon | whole | 0.00 / 0.00 | 0.00 / 0.00 | - | 0.00 / 0.00 | 0.00 / 0.00 | **0.00 / 0.01** | g10, size 7 |
| goldminer | operators | 0.00 / 0.00 | 0.00 / 0.08 | 0.00 / 0.00 | **0.00 / 0.12** | 0.00 / 0.07 | 0.00 / 0.05 | g09, size 4 |
| goldminer | whole | 0.00 / 0.00 | 0.00 / 0.03 | - | **0.00 / 0.05** | 0.00 / 0.00 | 0.00 / 0.04 | g09, size 4 |
| minigrid | operators | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.08 | **0.00 / 0.08** | 0.00 / 0.02 | 0.00 / 0.01 | goal, size 4 |
| minigrid | whole | 0.00 / 0.07 | 0.00 / 0.00 | - | 0.00 / 0.05 | 0.00 / 0.00 | **0.01 / 0.11** | g10, size 7 |
| office | operators | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | **0.00 / 0.02** | 0.00 / 0.02 | g10, size 6 |
| office | whole | 0.00 / 0.00 | 0.00 / 0.00 | - | 0.00 / 0.00 | **0.00 / 0.02** | 0.00 / 0.01 | g10, size 6 |
| taxi | operators | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.02 | 0.00 / 0.01 | **0.00 / 0.04** | 0.00 / 0.03 | goal, size 6 |
| taxi | whole | 0.00 / 0.00 | 0.00 / 0.00 | - | **0.00 / 0.00** | 0.00 / 0.00 | 0.00 / 0.00 | g10, size 4 |

## For few-shot

Few-shot has its own choice, fixed before any few-shot score of these networks on a validation or test map: zero-shot scores on the validation maps are 0 to 4% at size 5 and do not tell the settings apart, and the setting matters for learning. The rule is the same, the setting at size 5 and then the size with that setting, but the score is the success after learning on the validation maps for 50,000 steps, and ties are broken by the mean of the curve in place of the success on the training maps.

Each entry is the success on the validation maps / mean of the curve. **Bold** is the choice.

| Domain | Learner | discount 1.0, rate 0.8, size 5 | discount 0.9, rate 0.05, size 5 | discount 1.0, rate 0.8, a failure ends the episode, size 5 | size 4 | size 6 | size 7 | Chosen |
|---|---|---|---|---|---|---|---|---|
| boxworld | operators | 0.17 / 0.06 | 0.02 / 0.01 | 0.18 / 0.07 | 0.22 / 0.11 | 0.45 / 0.26 | 0.67 / 0.39 (2 seeds) | goal, size - |
| boxworld | whole | 0.28 / 0.13 | 0.03 / 0.02 | - | 0.22 / 0.10 | 0.43 / 0.21 | 0.48 / 0.27 (2 seeds) | g10, size - |
| craftworld | operators | 0.24 / 0.12 | 0.03 / 0.02 | 0.99 / 0.51 | 0.33 / 0.25 | 0.99 / 0.37 | **1.00 / 0.54** | goal, size 7 |
| craftworld | whole | 0.58 / 0.26 | 0.01 / 0.02 | - | 1.00 / 0.50 | 0.71 / 0.40 | 1.00 / 0.57 (2 seeds) | g10, size - |
| dungeon | operators | 0.00 / 0.00 | 0.00 / 0.00 | 0.10 / 0.02 | 0.12 / 0.02 | 0.00 / 0.00 | 0.00 / 0.00 (2 seeds) | goal, size - |
| dungeon | whole | 0.00 / 0.00 | 0.00 / 0.00 | - | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 (2 seeds) | g10, size - |
| goldminer | operators | 0.33 / 0.10 | 0.00 / 0.00 | 0.83 / 0.28 | 0.67 / 0.33 | 0.67 / 0.25 | 0.62 / 0.35 (2 seeds) | goal, size - |
| goldminer | whole | 0.00 / 0.00 | 0.00 / 0.00 | - | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 (2 seeds) | g10, size - |
| minigrid | operators | 0.00 / 0.00 | 0.00 / 0.00 | 0.82 / 0.37 | 0.66 / 0.29 | 0.00 / 0.00 | 1.00 / 0.48 (2 seeds) | goal, size - |
| minigrid | whole | 0.32 / 0.08 | 0.00 / 0.00 | - | 0.46 / 0.12 | 0.00 / 0.00 | 0.22 / 0.08 (2 seeds) | g10, size - |
| office | operators | 0.10 / 0.02 | 0.00 / 0.00 | 0.13 / 0.03 | 0.09 / 0.02 | 0.07 / 0.02 | **0.91 / 0.31** | goal, size 7 |
| office | whole | 0.00 / 0.00 | 0.00 / 0.00 | - | 0.00 / 0.00 | **0.02 / 0.01** | 0.00 / 0.00 | g10, size 6 |
| taxi | operators | 0.10 / 0.02 | 0.00 / 0.00 | 0.56 / 0.13 | 0.07 / 0.01 | 0.65 / 0.19 | **0.86 / 0.35** | goal, size 7 |
| taxi | whole | 0.08 / 0.02 | 0.00 / 0.00 | - | 0.00 / 0.00 | 0.03 / 0.01 | **0.19 / 0.06** | g10, size 7 |
