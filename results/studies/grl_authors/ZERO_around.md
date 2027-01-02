# GRL with the authors' code: zero-shot on the final test maps

Distances around obstacles; Office and Taxi have one version of the facts. Setting and feature size chosen on the validation maps (choice.py).

Success of the whole task without learning on the test maps, within the normal step limit: 300 steps, in Taxi and Box World the task's horizon (results/studies/no_feedback/FINAL_TEST.md). Five networks; mean over the sizes, 95% interval from resampling networks and maps. Made by table_zero.py.

| domain | maps | per operator | whole task | random actions, per operator | highest single network, any size | setting and size, per operator / whole task |
|---|---|---|---|---|---|---|
| MiniGrid | 96 | 0.002 [0.000, 0.008] | 0.000 [0.000, 0.000] | 0.000 | 0.031 | g10, 4 / g10, 4 |
| Dungeon World | 128 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.005 | 0.000 | goal, 5 / g10, 4 |
| CraftWorld | 96 | 0.026 [0.006, 0.056] | 0.015 [0.001, 0.037] | 0.010 | 0.125 | goal, 5 / g09, 5 |
| Gold Miner | 96 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 | 0.000 | goal, 7 / g10, 4 |
| Box World | 24 | 0.013 [0.001, 0.033] | 0.019 [0.004, 0.041] | 0.039 | 0.067 | goal, 7 / g10, 7 |
| Office | 96 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 | 0.000 | g10, 6 / g10, 6 |
| Taxi | 36 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 | 0.000 | goal, 6 / g10, 4 |
| Mean of 7 domains | | 0.006 [0.002, 0.011] | 0.005 [0.001, 0.009] | | | |

Not finished, left out: Taxi ten8, Taxi twenty.

| size | maps | per operator | whole task | per operator, within twice the plan's steps | whole task, within twice the plan's steps |
|---|---|---|---|---|---|
| MiniGrid 12x12 | 32 | 0.006 | 0.000 | 0.006 | 0.000 |
| MiniGrid 16x16 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| MiniGrid 20x20 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Dungeon World large room | 96 | 0.000 | 0.000 | 0.000 | 0.000 |
| Dungeon World 3 enemies | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| CraftWorld 10x10 | 32 | 0.048 | 0.027 | 0.048 | 0.027 |
| CraftWorld 12x12 | 32 | 0.017 | 0.010 | 0.017 | 0.010 |
| CraftWorld 14x14 | 32 | 0.012 | 0.006 | 0.012 | 0.006 |
| Gold Miner 8x8 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Gold Miner 10x10 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Gold Miner 12x12 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Box World three | 8 | 0.010 | 0.028 |  |  |
| Box World four | 8 | 0.000 | 0.001 |  |  |
| Box World ten | 8 | 0.030 | 0.028 |  |  |
| Office 15x12 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Office 18x15 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Office 21x18 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Taxi eight | 12 | 0.000 | 0.000 |  |  |
| Taxi ten | 12 | 0.000 | 0.000 |  |  |
| Taxi twelve | 12 | 0.000 | 0.000 |  |  |
