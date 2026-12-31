# GRL with the authors' code: zero-shot on the fresh maps

**OLD (Dec 30, 2026). Do not use these numbers.** They come from a cost of 250 for a failure and one fixed feature size (5). GRL is being retrained with the authors' handling of failures, and with its settings chosen on the validation maps.

Success of the whole task without learning on the test maps, within the normal step limit: 300 steps, in Taxi and Box World the task's horizon (results/studies/no_feedback/FINAL_TEST.md). Five networks; mean over the sizes, 95% interval from resampling networks and maps. Made by table_zero.py.

| domain | maps | per operator | whole task | random actions, per operator | highest single network, any size |
|---|---|---|---|---|---|
| MiniGrid | 96 | 0.000 [0.000, 0.000] | 0.008 [0.001, 0.022] | 0.000 | 0.042 |
| Dungeon World | 128 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.005 | 0.000 |
| CraftWorld | 96 | 0.022 [0.007, 0.042] | 0.029 [0.012, 0.049] | 0.010 | 0.094 |
| Gold Miner | 96 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 | 0.000 |
| Box World | not run | | | | |
| Office | 64 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.016 | 0.000 |
| Taxi | not run | | | | |
| Mean of 5 domains | | 0.004 [0.001, 0.009] | 0.007 [0.003, 0.012] | | |

| size | maps | per operator | whole task | per operator, within twice the plan's steps | whole task, within twice the plan's steps |
|---|---|---|---|---|---|
| MiniGrid 12x12 | 32 | 0.000 | 0.012 | 0.000 | 0.010 |
| MiniGrid 16x16 | 32 | 0.000 | 0.010 | 0.000 | 0.010 |
| MiniGrid 20x20 | 32 | 0.000 | 0.002 | 0.000 | 0.002 |
| Dungeon World large room | 96 | 0.000 | 0.000 | 0.000 | 0.000 |
| Dungeon World 3 enemies | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| CraftWorld 10x10 | 32 | 0.044 | 0.050 | 0.044 | 0.050 |
| CraftWorld 12x12 | 32 | 0.023 | 0.025 | 0.023 | 0.025 |
| CraftWorld 14x14 | 32 | 0.000 | 0.012 | 0.000 | 0.012 |
| Gold Miner 8x8 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Gold Miner 10x10 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Gold Miner 12x12 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Office new places | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Office 6 items | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
