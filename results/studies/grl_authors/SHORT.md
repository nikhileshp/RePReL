# Success with short tasks

**OLD (Dec 30, 2026). Do not use these numbers.** They come from a cost of 250 for a failure and one fixed feature size (5). GRL is being retrained with the authors' handling of failures, and with its settings chosen on the validation maps.

Tasks start this many steps from their end, on the same maps. GRL trains on 50,000 steps per part. Made by table_short.py.

| domain | learner | steps to the end | seeds | maps | random actions | GRL, no training on these maps | GRL after 50,000 steps on them |
|---|---|---|---|---|---|---|---|
| craftworld | operators | 2 | 3 | training, network alone | 0.10 | 0.80 [0.74, 0.87] | |
| | | | | 8x8 | 0.16 | 0.73 [0.72, 0.76] | 1.00 [1.00, 1.00] |
| | | | | 10x10 | 0.08 | 0.85 [0.76, 0.89] | 1.00 [1.00, 1.00] |
| craftworld | operators | 4 | 3 | training, network alone | 0.01 | 0.58 [0.54, 0.62] | |
| | | | | 8x8 | 0.02 | 0.48 [0.43, 0.52] | 1.00 [1.00, 1.00] |
| | | | | 10x10 | 0.00 | 0.63 [0.32, 0.81] | 1.00 [0.99, 1.00] |
| craftworld | operators | 8 | 3 | training, network alone | 0.02 | 0.19 [0.14, 0.25] | |
| | | | | 8x8 | 0.00 | 0.15 [0.07, 0.22] | 1.00 [1.00, 1.00] |
| | | | | 10x10 | 0.00 | 0.10 [0.07, 0.16] | 0.99 [0.96, 1.00] |
| craftworld | operators | 16 | 3 | training, network alone | 0.01 | 0.06 [0.05, 0.07] | |
| | | | | 8x8 | 0.00 | 0.00 [0.00, 0.00] | 0.86 [0.62, 1.00] |
| | | | | 10x10 | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| craftworld | whole | 2 | 3 | training, network alone | 0.11 | 0.76 [0.73, 0.81] | |
| | | | | 8x8 | 0.17 | 0.80 [0.76, 0.84] | 1.00 [1.00, 1.00] |
| | | | | 10x10 | 0.10 | 0.94 [0.92, 0.97] | 1.00 [1.00, 1.00] |
| craftworld | whole | 4 | 3 | training, network alone | 0.01 | 0.47 [0.45, 0.49] | |
| | | | | 8x8 | 0.02 | 0.47 [0.42, 0.52] | 1.00 [1.00, 1.00] |
| | | | | 10x10 | 0.02 | 0.67 [0.60, 0.73] | 1.00 [1.00, 1.00] |
| craftworld | whole | 8 | 3 | training, network alone | 0.02 | 0.15 [0.08, 0.18] | |
| | | | | 8x8 | 0.00 | 0.12 [0.10, 0.14] | 1.00 [1.00, 1.00] |
| | | | | 10x10 | 0.00 | 0.11 [0.08, 0.14] | 1.00 [1.00, 1.00] |
| craftworld | whole | 16 | 3 | training, network alone | 0.01 | 0.02 [0.00, 0.03] | |
| | | | | 8x8 | 0.00 | 0.00 [0.00, 0.00] | 0.69 [0.08, 1.00] |
| | | | | 10x10 | 0.00 | 0.00 [0.00, 0.00] | 0.64 [0.00, 0.96] |
| dungeon | operators | 2 | 3 | training, network alone | 0.11 | 1.00 [1.00, 1.00] | |
| | | | | large room | 0.12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| | | | | 3 enemies | 0.12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| dungeon | operators | 4 | 3 | training, network alone | 0.02 | 0.85 [0.56, 1.00] | |
| | | | | large room | 0.02 | 0.22 [0.00, 0.66] | 1.00 [1.00, 1.00] |
| | | | | 3 enemies | 0.01 | 0.21 [0.00, 0.63] | 1.00 [1.00, 1.00] |
| dungeon | operators | 8 | 3 | training, network alone | 0.00 | 0.27 [0.11, 0.42] | |
| | | | | large room | 0.00 | 0.26 [0.00, 0.60] | 1.00 [1.00, 1.00] |
| | | | | 3 enemies | 0.00 | 0.20 [0.00, 0.52] | 1.00 [1.00, 1.00] |
| dungeon | operators | 16 | 2 | training, network alone | 0.00 | 0.00 [0.00, 0.00] | |
| | | | | large room | 0.00 | 0.05 [0.00, 0.11] | 0.58 [0.50, 0.66] |
| | | | | 3 enemies | 0.00 | 0.00 [0.00, 0.00] | 0.13 [0.07, 0.20] |
| dungeon | whole | 2 | 3 | training, network alone | 0.11 | 1.00 [1.00, 1.00] | |
| | | | | large room | 0.12 | 0.67 [0.00, 1.00] | 1.00 [1.00, 1.00] |
| | | | | 3 enemies | 0.12 | 0.67 [0.00, 1.00] | 1.00 [1.00, 1.00] |
| dungeon | whole | 4 | 3 | training, network alone | 0.02 | 0.81 [0.53, 1.00] | |
| | | | | large room | 0.02 | 0.13 [0.00, 0.38] | 1.00 [1.00, 1.00] |
| | | | | 3 enemies | 0.01 | 0.13 [0.00, 0.39] | 1.00 [1.00, 1.00] |
| dungeon | whole | 8 | 3 | training, network alone | 0.00 | 0.07 [0.00, 0.14] | |
| | | | | large room | 0.00 | 0.00 [0.00, 0.00] | 0.67 [0.00, 1.00] |
| | | | | 3 enemies | 0.00 | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] |
| dungeon | whole | 16 | 2 | training, network alone | 0.00 | 0.00 [0.00, 0.00] | |
| | | | | large room | 0.00 | 0.00 [0.00, 0.00] | 0.38 [0.00, 0.76] |
| | | | | 3 enemies | 0.00 | 0.00 [0.00, 0.00] | 0.55 [0.12, 0.98] |
| goldminer | operators | 2 | 3 | training, network alone | 0.33 | 0.00 [0.00, 0.00] | |
| | | | | 6x6 | 0.38 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| | | | | 8x8 | 0.38 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| goldminer | operators | 4 | 3 | training, network alone | 0.07 | 0.74 [0.43, 1.00] | |
| | | | | 6x6 | 0.08 | 0.70 [0.10, 1.00] | 0.95 [0.85, 1.00] |
| | | | | 8x8 | 0.05 | 0.53 [0.00, 1.00] | 0.33 [0.00, 1.00] |
| goldminer | operators | 8 | 3 | training, network alone | 0.02 | 0.08 [0.00, 0.12] | |
| | | | | 6x6 | 0.01 | 0.15 [0.00, 0.33] | 0.62 [0.15, 0.85] |
| | | | | 8x8 | 0.00 | 0.13 [0.05, 0.25] | 0.67 [0.00, 1.00] |
| goldminer | operators | 16 | 2 | training, network alone | 0.04 | 0.01 [0.00, 0.03] | |
| | | | | 6x6 | 0.00 | 0.00 [0.00, 0.00] | 0.07 [0.00, 0.15] |
| | | | | 8x8 | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| goldminer | whole | 2 | 3 | training, network alone | 0.33 | 1.00 [1.00, 1.00] | |
| | | | | 6x6 | 0.38 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| | | | | 8x8 | 0.38 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| goldminer | whole | 4 | 3 | training, network alone | 0.07 | 1.00 [1.00, 1.00] | |
| | | | | 6x6 | 0.08 | 0.98 [0.95, 1.00] | 0.90 [0.70, 1.00] |
| | | | | 8x8 | 0.05 | 0.98 [0.95, 1.00] | 0.33 [0.00, 1.00] |
| goldminer | whole | 8 | 3 | training, network alone | 0.02 | 0.08 [0.06, 0.12] | |
| | | | | 6x6 | 0.01 | 0.31 [0.08, 0.49] | 1.00 [1.00, 1.00] |
| | | | | 8x8 | 0.00 | 0.18 [0.00, 0.55] | 0.78 [0.35, 1.00] |
| goldminer | whole | 16 | 3 | training, network alone | 0.06 | 0.15 [0.03, 0.29] | |
| | | | | 6x6 | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| | | | | 8x8 | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| minigrid | operators | 2 | 3 | training, network alone | 0.25 | 0.69 [0.06, 1.00] | |
| | | | | 3 extra keys | 0.25 | 0.67 [0.00, 1.00] | 1.00 [1.00, 1.00] |
| | | | | 16x16 | 0.28 | 0.67 [0.00, 1.00] | 0.33 [0.00, 1.00] |
| minigrid | operators | 4 | 3 | training, network alone | 0.10 | 0.62 [0.00, 0.93] | |
| | | | | 3 extra keys | 0.07 | 0.67 [0.00, 1.00] | 1.00 [1.00, 1.00] |
| | | | | 16x16 | 0.08 | 0.09 [0.00, 0.18] | 0.67 [0.02, 1.00] |
| minigrid | operators | 8 | 3 | training, network alone | 0.01 | 0.17 [0.00, 0.52] | |
| | | | | 3 extra keys | 0.00 | 0.28 [0.00, 0.85] | 0.51 [0.02, 0.89] |
| | | | | 16x16 | 0.00 | 0.03 [0.00, 0.07] | 0.77 [0.33, 1.00] |
| minigrid | operators | 16 | 2 | training, network alone | 0.00 | 0.03 [0.00, 0.07] | |
| | | | | 3 extra keys | 0.00 | 0.02 [0.00, 0.03] | 0.63 [0.31, 0.95] |
| | | | | 16x16 | 0.00 | 0.39 [0.00, 0.77] | 0.27 [0.00, 0.54] |
| minigrid | whole | 2 | 3 | training, network alone | 0.25 | 1.00 [1.00, 1.00] | |
| | | | | 3 extra keys | 0.25 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| | | | | 16x16 | 0.28 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| minigrid | whole | 4 | 3 | training, network alone | 0.10 | 0.96 [0.95, 0.97] | |
| | | | | 3 extra keys | 0.07 | 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00] |
| | | | | 16x16 | 0.08 | 0.98 [0.98, 0.98] | 1.00 [1.00, 1.00] |
| minigrid | whole | 8 | 3 | training, network alone | 0.01 | 0.52 [0.36, 0.69] | |
| | | | | 3 extra keys | 0.00 | 0.87 [0.74, 0.96] | 1.00 [1.00, 1.00] |
| | | | | 16x16 | 0.00 | 0.28 [0.00, 0.63] | 0.41 [0.00, 1.00] |
| minigrid | whole | 16 | 2 | training, network alone | 0.00 | 0.00 [0.00, 0.00] | |
| | | | | 3 extra keys | 0.00 | 0.01 [0.00, 0.02] | 0.71 [0.55, 0.87] |
| | | | | 16x16 | 0.00 | 0.01 [0.00, 0.03] | 0.01 [0.00, 0.03] |
| office | operators | 2 | 3 | training, network alone | 0.37 | 0.35 [0.29, 0.47] | |
| | | | | new places | 0.27 | 0.24 [0.24, 0.24] | 1.00 [1.00, 1.00] |
| | | | | 6 items | 0.24 | 0.08 [0.05, 0.14] | 1.00 [1.00, 1.00] |
| office | operators | 4 | 3 | training, network alone | 0.08 | 0.47 [0.40, 0.55] | |
| | | | | new places | 0.03 | 0.23 [0.22, 0.26] | 1.00 [1.00, 1.00] |
| | | | | 6 items | 0.05 | 0.18 [0.16, 0.19] | 1.00 [1.00, 1.00] |
| office | operators | 8 | 3 | training, network alone | 0.00 | 0.18 [0.15, 0.19] | |
| | | | | new places | 0.01 | 0.10 [0.10, 0.10] | 1.00 [1.00, 1.00] |
| | | | | 6 items | 0.00 | 0.11 [0.00, 0.20] | 1.00 [1.00, 1.00] |
| office | operators | 16 | 2 | training, network alone | 0.00 | 0.15 [0.00, 0.30] | |
| | | | | new places | 0.00 | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] |
| | | | | 6 items | 0.00 | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] |
| office | whole | 2 | 3 | training, network alone | 0.37 | 0.45 [0.35, 0.65] | |
| | | | | new places | 0.27 | 0.25 [0.12, 0.41] | 1.00 [1.00, 1.00] |
| | | | | 6 items | 0.24 | 0.19 [0.14, 0.29] | 1.00 [1.00, 1.00] |
| office | whole | 4 | 3 | training, network alone | 0.08 | 0.43 [0.40, 0.50] | |
| | | | | new places | 0.03 | 0.17 [0.04, 0.30] | 1.00 [1.00, 1.00] |
| | | | | 6 items | 0.05 | 0.22 [0.16, 0.29] | 0.99 [0.97, 1.00] |
| office | whole | 8 | 3 | training, network alone | 0.00 | 0.21 [0.19, 0.23] | |
| | | | | new places | 0.01 | 0.07 [0.00, 0.10] | 1.00 [1.00, 1.00] |
| | | | | 6 items | 0.00 | 0.16 [0.08, 0.28] | 1.00 [1.00, 1.00] |
| office | whole | 16 | 2 | training, network alone | 0.00 | 0.02 [0.00, 0.04] | |
| | | | | new places | 0.00 | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] |
| | | | | 6 items | 0.00 | 0.00 [0.00, 0.00] | 0.83 [0.81, 0.84] |
