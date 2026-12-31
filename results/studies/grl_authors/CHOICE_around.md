# GRL's learning setting and feature size, chosen on the validation maps

Distances around obstacles.

## For zero-shot

Fixed before the first score. Every network learns on the training maps only and is frozen on the validation maps. The score is the success within the task's step limit, mean over seeds 0 to 2; ties (to two decimals) are broken by the success of the frozen network on the training maps, then by the smaller size, and between the settings by g10. First the setting at size 5, then the size (4 to 7) with that setting; one choice per domain and learner.

Added before any validation score of a per-operator learner existed: these learners have a third setting, "goal", in which a failure ends the episode and costs 250, a full episode. Most of their failures are broken preconditions of the operator, which exist only because we split the task; the authors' tasks have nothing like them, and the waiting steps made up most of the learning.

Each entry is the success on the validation maps / on the training maps. **Bold** is the choice.

| Domain | Learner | discount 1.0, rate 0.8, size 5 | discount 0.9, rate 0.05, size 5 | discount 1.0, rate 0.8, a failure ends the episode, size 5 | size 4 | size 6 | size 7 | Chosen |
|---|---|---|---|---|---|---|---|---|
| boxworld | operators | 0.00 / 0.02 | 0.00 / 0.03 | 0.00 / 0.09 | 0.00 / 0.04 | 0.00 / 0.22 (2 seeds) | 0.19 / 0.37 (2 seeds) | goal, size - |
| boxworld | whole | 0.00 / 0.09 | 0.00 / 0.00 | - | 0.00 / 0.01 | 0.00 / 0.14 (2 seeds) | 0.09 / 0.28 (2 seeds) | g10, size - |
| craftworld | operators | 0.02 / 0.11 | 0.03 / 0.15 | 0.05 / 0.32 | 0.03 / 0.15 | 0.02 / 0.24 (2 seeds) | 0.00 / 0.20 (2 seeds) | goal, size - |
| craftworld | whole | 0.03 / 0.15 | 0.05 / 0.11 | - | 0.02 / 0.09 | 0.05 / 0.20 (2 seeds) | 0.02 / 0.15 (2 seeds) | g09, size - |
| dungeon | operators | 0.00 / 0.00 | 0.00 / 0.01 | 0.00 / 0.18 | 0.00 / 0.23 (2 seeds) | 0.00 / 0.10 (2 seeds) | 0.00 / 0.00 (2 seeds) | goal, size - |
| dungeon | whole | 0.00 / 0.00 | 0.00 / 0.00 | - | 0.00 / 0.00 (2 seeds) | 0.00 / 0.00 (2 seeds) | 0.00 / 0.00 (2 seeds) | g10, size - |
| goldminer | operators | 0.00 / 0.03 | 0.00 / 0.02 | 0.00 / 0.05 | 0.00 / 0.10 (2 seeds) | 0.00 / 0.00 (2 seeds) | 0.00 / 0.09 (2 seeds) | goal, size - |
| goldminer | whole | 0.00 / 0.00 | 0.00 / 0.00 | - | 0.00 / 0.00 (2 seeds) | 0.00 / 0.00 (2 seeds) | 0.00 / 0.00 (2 seeds) | g10, size - |
| minigrid | operators | 0.00 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.03 (2 seeds) | 0.00 / 0.00 (2 seeds) | 0.00 / 0.00 (2 seeds) | g10, size - |
| minigrid | whole | 0.00 / 0.04 | 0.00 / 0.00 | - | 0.00 / 0.08 (2 seeds) | 0.00 / 0.05 (2 seeds) | 0.00 / 0.05 (2 seeds) | g10, size - |
| office | operators | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 (2 seeds) | 0.00 / 0.02 (2 seeds) | 0.00 / 0.00 (1 seeds) | g10, size - |
| office | whole | 0.00 / 0.00 | 0.00 / 0.00 | - | 0.00 / 0.00 (2 seeds) | 0.00 / 0.04 (2 seeds) | 0.00 / 0.01 (2 seeds) | g10, size - |
| taxi | operators | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.02 | 0.00 / 0.00 (2 seeds) | 0.00 / 0.06 (2 seeds) | 0.00 / 0.00 (1 seeds) | goal, size - |
| taxi | whole | 0.00 / 0.00 | 0.00 / 0.00 | - | 0.00 / 0.00 (2 seeds) | 0.00 / 0.00 (2 seeds) | 0.00 / 0.00 (1 seeds) | g10, size - |

## For few-shot

Few-shot has its own choice, fixed before any few-shot score of these networks on a validation or test map: zero-shot scores on the validation maps are 0 to 4% at size 5 and do not tell the settings apart, and the setting matters for learning. The rule is the same, the setting at size 5 and then the size with that setting, but the score is the success after learning on the validation maps for 50,000 steps, and ties are broken by the mean of the curve in place of the success on the training maps.

Each entry is the success on the validation maps / mean of the curve. **Bold** is the choice.

| Domain | Learner | discount 1.0, rate 0.8, size 5 | discount 0.9, rate 0.05, size 5 | discount 1.0, rate 0.8, a failure ends the episode, size 5 | size 4 | size 6 | size 7 | Chosen |
|---|---|---|---|---|---|---|---|---|
