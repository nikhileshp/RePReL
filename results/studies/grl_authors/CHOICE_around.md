# GRL's learning setting and feature size, chosen on the validation maps

Distances around obstacles.

## For zero-shot

Fixed before the first score. Every network learns on the training maps only and is frozen on the validation maps. The score is the success within the task's step limit, mean over seeds 0 to 2; ties (to two decimals) are broken by the success of the frozen network on the training maps, then by the smaller size, and between the settings by g10. First the setting at size 5, then the size (4 to 7) with that setting; one choice per domain and learner.

Added before any validation score of a per-operator learner existed: these learners have a third setting, "goal", in which a failure ends the episode and costs 250, a full episode. Most of their failures are broken preconditions of the operator, which exist only because we split the task; the authors' tasks have nothing like them, and the waiting steps made up most of the learning.

Each entry is the success on the validation maps / on the training maps. **Bold** is the choice.

| Domain | Learner | discount 1.0, rate 0.8, size 5 | discount 0.9, rate 0.05, size 5 | discount 1.0, rate 0.8, a failure ends the episode, size 5 | size 4 | size 6 | size 7 | Chosen |
|---|---|---|---|---|---|---|---|---|
| boxworld | operators | 0.00 / 0.02 | 0.00 / 0.03 | 0.00 / 0.09 | 0.00 / 0.04 | 0.00 / 0.26 | **0.15 / 0.32** | goal, size 7 |
| boxworld | whole | 0.00 / 0.09 | 0.00 / 0.00 | - | 0.00 / 0.01 | 0.01 / 0.14 | **0.07 / 0.31** | g10, size 7 |
| craftworld | operators | 0.02 / 0.11 | 0.03 / 0.15 | **0.05 / 0.32** | 0.03 / 0.15 | 0.03 / 0.20 | 0.01 / 0.21 | goal, size 5 |
| craftworld | whole | 0.03 / 0.15 | **0.05 / 0.11** | - | 0.02 / 0.09 | 0.03 / 0.15 | 0.02 / 0.16 | g09, size 5 |
| dungeon | operators | 0.00 / 0.00 | 0.00 / 0.01 | **0.00 / 0.18** | 0.00 / 0.16 | 0.00 / 0.13 | 0.00 / 0.00 | goal, size 5 |
| dungeon | whole | 0.00 / 0.00 | 0.00 / 0.00 | - | **0.00 / 0.00** | 0.00 / 0.00 | 0.00 / 0.00 | g10, size 4 |
| goldminer | operators | 0.00 / 0.03 | 0.00 / 0.02 | 0.00 / 0.05 | 0.00 / 0.07 | 0.00 / 0.09 | **0.00 / 0.16** | goal, size 7 |
| goldminer | whole | 0.00 / 0.00 | 0.00 / 0.00 | - | **0.00 / 0.00** | 0.00 / 0.00 | 0.00 / 0.00 | g10, size 4 |
| minigrid | operators | 0.00 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 | **0.00 / 0.05** | 0.00 / 0.02 | 0.00 / 0.00 | g10, size 4 |
| minigrid | whole | 0.00 / 0.04 | 0.00 / 0.00 | - | **0.00 / 0.07** | 0.00 / 0.03 | 0.00 / 0.06 | g10, size 4 |
| office | operators | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | **0.00 / 0.02** | 0.00 / 0.02 | g10, size 6 |
| office | whole | 0.00 / 0.00 | 0.00 / 0.00 | - | 0.00 / 0.00 | **0.00 / 0.02** | 0.00 / 0.01 | g10, size 6 |
| taxi | operators | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.02 | 0.00 / 0.01 | **0.00 / 0.04** | 0.00 / 0.03 | goal, size 6 |
| taxi | whole | 0.00 / 0.00 | 0.00 / 0.00 | - | **0.00 / 0.00** | 0.00 / 0.00 | 0.00 / 0.00 | g10, size 4 |

## For few-shot

Few-shot has its own choice, fixed before any few-shot score of these networks on a validation or test map: zero-shot scores on the validation maps are 0 to 4% at size 5 and do not tell the settings apart, and the setting matters for learning. The rule is the same, the setting at size 5 and then the size with that setting, but the score is the success after learning on the validation maps for 50,000 steps, and ties are broken by the mean of the curve in place of the success on the training maps.

Each entry is the success on the validation maps / mean of the curve. **Bold** is the choice.

| Domain | Learner | discount 1.0, rate 0.8, size 5 | discount 0.9, rate 0.05, size 5 | discount 1.0, rate 0.8, a failure ends the episode, size 5 | size 4 | size 6 | size 7 | Chosen |
|---|---|---|---|---|---|---|---|---|
| boxworld | operators | 0.38 / 0.16 | 0.09 / 0.03 | 0.31 / 0.14 | 0.13 / 0.05 | 0.44 / 0.25 | 0.78 / 0.51 (2 seeds) | g10, size - |
| boxworld | whole | 0.42 / 0.23 | 0.05 / 0.01 | - | 0.15 / 0.07 | 0.45 / 0.28 | 0.44 / 0.31 (2 seeds) | g10, size - |
| craftworld | operators | 0.67 / 0.34 | 0.02 / 0.02 | 1.00 / 0.47 | 1.00 / 0.59 | 1.00 / 0.50 | 1.00 / 0.58 (2 seeds) | goal, size - |
| craftworld | whole | 0.67 / 0.32 | 0.06 / 0.04 | - | 0.95 / 0.41 | 0.93 / 0.38 | 1.00 / 0.70 (2 seeds) | g10, size - |
| dungeon | operators | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.06 / 0.02 | 0.00 / 0.00 (2 seeds) | g10, size - |
| dungeon | whole | 0.00 / 0.00 | 0.00 / 0.00 | - | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 (2 seeds) | g10, size - |
| goldminer | operators | 0.08 / 0.03 | 0.00 / 0.00 | 0.67 / 0.28 | 0.25 / 0.05 | 0.92 / 0.40 | 0.38 / 0.20 (2 seeds) | goal, size - |
| goldminer | whole | 0.00 / 0.00 | 0.00 / 0.00 | - | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 (2 seeds) | g10, size - |
| minigrid | operators | 0.08 / 0.02 | 0.00 / 0.00 | 0.33 / 0.13 | 0.05 / 0.02 | 0.32 / 0.08 | 0.93 / 0.29 (2 seeds) | goal, size - |
| minigrid | whole | 0.45 / 0.12 | 0.00 / 0.00 | - | 0.41 / 0.10 | 0.31 / 0.10 | 0.04 / 0.02 (2 seeds) | g10, size - |
| office | operators | 0.10 / 0.02 | 0.00 / 0.00 | 0.13 / 0.03 | 0.09 / 0.02 | 0.05 / 0.01 (2 seeds) | 0.90 / 0.28 (2 seeds) | goal, size - |
| office | whole | 0.00 / 0.00 | 0.00 / 0.00 | - | 0.00 / 0.00 | 0.02 / 0.01 | 0.00 / 0.00 (2 seeds) | g10, size - |
| taxi | operators | 0.10 / 0.02 | 0.00 / 0.00 | 0.56 / 0.13 | 0.07 / 0.01 | 0.65 / 0.19 | 0.88 / 0.38 (2 seeds) | goal, size - |
| taxi | whole | 0.08 / 0.02 | 0.00 / 0.00 | - | 0.00 / 0.00 | 0.03 / 0.01 | 0.15 / 0.05 (2 seeds) | g10, size - |
