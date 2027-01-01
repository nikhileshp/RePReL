# GRL with the authors' code: zero-shot on the final test maps

Distances through obstacles; Office and Taxi have one version of the facts. Setting and feature size chosen on the validation maps (choice.py).

Success of the whole task without learning on the test maps, within the normal step limit: 300 steps, in Taxi and Box World the task's horizon (results/studies/no_feedback/FINAL_TEST.md). Five networks; mean over the sizes, 95% interval from resampling networks and maps. Made by table_zero.py.

| domain | maps | per operator | whole task | random actions, per operator | highest single network, any size | setting and size, per operator / whole task |
|---|---|---|---|---|---|---|
| MiniGrid | 96 | 0.006 [0.000, 0.017] | 0.002 [0.000, 0.007] | 0.000 | 0.031 | goal, 4 / g10, 7 |
| Dungeon World | 128 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.005 | 0.000 | goal, 7 / g10, 7 |
| CraftWorld | 96 | 0.033 [0.014, 0.058] | 0.015 [0.001, 0.033] | 0.010 | 0.094 | goal, 6 / g09, 5 |
| Gold Miner | 96 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 | 0.000 | g09, 4 / g09, 4 |
| Box World | 24 | 0.001 [0.000, 0.004] | 0.001 [0.000, 0.002] | 0.039 | 0.008 | goal, 6 / g10, 5 |
| Office | 96 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 | 0.000 | g10, 6 / g10, 6 |
| Taxi | 36 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 | 0.000 | goal, 6 / g10, 4 |
| Mean of 7 domains | | 0.006 [0.003, 0.009] | 0.002 [0.000, 0.005] | | | |

Not finished, left out: Taxi ten8, Taxi twenty.

| size | maps | per operator | whole task | per operator, within twice the plan's steps | whole task, within twice the plan's steps |
|---|---|---|---|---|---|
| MiniGrid 12x12 | 32 | 0.010 | 0.006 | 0.010 | 0.006 |
| MiniGrid 16x16 | 32 | 0.004 | 0.000 | 0.004 | 0.000 |
| MiniGrid 20x20 | 32 | 0.002 | 0.000 | 0.002 | 0.000 |
| Dungeon World large room | 96 | 0.000 | 0.000 | 0.000 | 0.000 |
| Dungeon World 3 enemies | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| CraftWorld 10x10 | 32 | 0.058 | 0.031 | 0.058 | 0.031 |
| CraftWorld 12x12 | 32 | 0.037 | 0.004 | 0.037 | 0.004 |
| CraftWorld 14x14 | 32 | 0.004 | 0.008 | 0.004 | 0.006 |
| Gold Miner 8x8 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Gold Miner 10x10 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Gold Miner 12x12 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Box World three | 8 | 0.000 | 0.000 |  |  |
| Box World four | 8 | 0.000 | 0.000 |  |  |
| Box World ten | 8 | 0.003 | 0.002 |  |  |
| Office 15x12 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Office 18x15 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Office 21x18 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Taxi eight | 12 | 0.000 | 0.000 |  |  |
| Taxi ten | 12 | 0.000 | 0.000 |  |  |
| Taxi twelve | 12 | 0.000 | 0.000 |  |  |
