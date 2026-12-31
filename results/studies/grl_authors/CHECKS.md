# GRL with the authors' code: paper check and 10 times more training

**OLD in part (Dec 30, 2026).** The check on the four domains of the GRL paper is current. Do not use the numbers on our own domains: they come from the first setup, with a wrong reward.

OUT OF DATE: its own-domain part is from the first setup (see README); the runs are being repeated.

## Zero-shot on the four domains of the GRL paper

10 runs, 100 episodes each, the authors' code and configurations. Paper values are read off the curves of its Figure 3 by eye. Higher is better.

| domain | instance | paper, about | ours, mean [lowest, highest run] | random actions |
|---|---|---|---|---|
| sysadmin | 5 | 540 | 535.2 [486.9, 561.1] | 452.4 |
| sysadmin | 6 | 475 | 469.6 [426.9, 514.0] | 396.0 |
| sysadmin | 7 | 590 | 586.0 [532.9, 628.7] | 512.0 |
| sysadmin | 8 | 485 | 484.3 [430.3, 509.1] | 431.4 |
| sysadmin | 9 | 705 | 686.4 [613.2, 720.9] | 623.7 |
| sysadmin | 10 | 540 | 537.9 [478.4, 558.1] | 486.7 |
| academic_advising | 5 | -157 | -159.0 [-205.0, -136.1] | -258.9 |
| academic_advising | 7 | -163 | -157.4 [-175.5, -119.6] | -256.8 |
| academic_advising | 9 | -203 | -212.5 [-238.1, -188.3] | -255.3 |
| game_of_life | 5 | 175 | 175.5 [129.4, 203.2] | 199.1 |
| game_of_life | 6 | 225 | 223.4 [206.6, 230.0] | 226.0 |
| game_of_life | 7 | 222 | 226.1 [173.8, 246.8] | 265.9 |
| game_of_life | 8 | 268 | 264.9 [216.0, 296.5] | 286.6 |
| game_of_life | 9 | 302 | 298.9 [274.6, 312.7] | 315.2 |
| game_of_life | 10 | 153 | 153.4 [104.8, 199.6] | 188.7 |
| wildfire | 5 | -230 | -289.5 [-639.7, -177.1] | -1803.8 |
| wildfire | 6 | -370 | -613.2 [-1835.8, -239.5] | -2354.8 |
| wildfire | 7 | -1100 | -1472.2 [-4749.9, -521.5] | -3148.2 |
| wildfire | 8 | -950 | -1330.7 [-4440.8, -484.1] | -2924.5 |
| wildfire | 9 | -2000 | -2162.4 [-5902.5, -941.6] | -4243.9 |
| wildfire | 10 | -900 | -794.7 [-2371.2, -379.6] | -3500.1 |

## Our domains, 10 times as many training episodes

| domain | learner | seed | training steps (millions) | training maps, parts 1 / 2 / 3 | training maps, network alone | test set | zero-shot | after 50,000 steps |
|---|---|---|---|---|---|---|---|---|
| craftworld | operators | 0 | 3.1 | 1.00 / 0.53 / 0.70 | 0.02 | 8x8 | 0.00 | 0.00 |
| | | | | | | 10x10 | 0.00 | 0.00 |
| craftworld | operators | 1 | 5.0 | 1.00 / 0.20 / 0.57 | 0.03 | 8x8 | 0.00 | 0.00 |
| | | | | | | 10x10 | 0.00 | 0.00 |
| craftworld | operators | 2 | 4.8 | 0.97 / 0.20 / 0.67 | 0.09 | 8x8 | 0.00 | 0.00 |
| | | | | | | 10x10 | 0.00 | 0.00 |
| craftworld | whole | 0 | 3.0 | 1.00 / 0.83 / 0.10 | 0.02 | 8x8 | 0.00 | 0.00 |
| | | | | | | 10x10 | 0.00 | 0.00 |
| craftworld | whole | 1 | 2.9 | 1.00 / 0.83 / 0.10 | 0.01 | 8x8 | 0.00 | 0.00 |
| | | | | | | 10x10 | 0.00 | 0.00 |
| craftworld | whole | 2 | 7.0 | 0.20 / 0.00 / 0.00 | 0.01 | 8x8 | 0.00 | 0.00 |
| | | | | | | 10x10 | 0.03 | 0.00 |
| goldminer | whole | 0 | 5.3 | 1.00 / 0.00 / 0.00 | 0.00 | 6x6 | 0.00 | 0.00 |
| | | | | | | 8x8 | 0.00 | 0.00 |
| goldminer | whole | 1 | 2.5 | 1.00 / 1.00 / 0.25 | 0.00 | 6x6 | 0.00 | 0.00 |
| | | | | | | 8x8 | 0.00 | 0.00 |
| goldminer | whole | 2 | 1.1 | 1.00 / 1.00 / 1.00 | 0.00 | 6x6 | 0.00 | 0.00 |
| | | | | | | 8x8 | 0.00 | 0.00 |
| minigrid | operators | 0 | 8.1 | 0.27 / 0.00 / 0.00 | 0.00 | 3 extra keys | 0.00 | 0.00 |
| | | | | | | 16x16 | 0.00 | 0.00 |
| minigrid | operators | 1 | 1.4 | 0.73 / 0.76 / 1.00 | 0.00 | 3 extra keys | 0.00 | 1.00 |
| | | | | | | 16x16 | 0.00 | 0.00 |
| minigrid | operators | 2 | 6.6 | 0.73 / 0.00 / 0.00 | 0.00 | 3 extra keys | 0.00 | 0.00 |
| | | | | | | 16x16 | 0.00 | 0.00 |
| minigrid | whole | 0 | 1.0 | 1.00 / 1.00 / 1.00 | 0.01 | 3 extra keys | 0.00 | 0.88 |
| | | | | | | 16x16 | 0.00 | 0.00 |
| minigrid | whole | 1 | 0.9 | 1.00 / 1.00 / 1.00 | 0.00 | 3 extra keys | 0.00 | 0.77 |
| | | | | | | 16x16 | 0.00 | 0.00 |
| minigrid | whole | 2 | 1.0 | 1.00 / 1.00 / 1.00 | 0.00 | 3 extra keys | 0.00 | 0.80 |
| | | | | | | 16x16 | 0.00 | 0.00 |
