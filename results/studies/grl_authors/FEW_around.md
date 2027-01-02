# GRL few-shot on the final maps, distances around obstacles

Mean success within the normal step limit over 4 groups of maps, one network seed each; in brackets the lowest and highest group at 1M steps. GRL continues its own Q-learning, no LLM. Office has one version of the facts.

| Domain | Maps | Learner | 0 | 50k | 100k | 500k | 1M |
|---|---|---|---|---|---|---|---|
| CraftWorld | 10x10 | per operator | 0.04 | 0.81 | 0.92 | 1.00 | 1.00 [1.00, 1.00] |
| CraftWorld | 10x10 | whole task | 0.01 | 0.62 | 0.84 | 1.00 | 1.00 [1.00, 1.00] |
| CraftWorld | 12x12 | per operator | 0.02 | 0.28 | 0.54 | 0.97 | 0.99 [0.96, 1.00] |
| CraftWorld | 12x12 | whole task | 0.00 | 0.19 | 0.44 | 0.89 | 0.95 [0.83, 1.00] |
| CraftWorld | 14x14 | per operator | 0.00 | 0.14 | 0.23 | 0.81 | 0.98 [0.92, 1.00] |
| CraftWorld | 14x14 | whole task | 0.01 | 0.09 | 0.35 | 0.75 | 0.78 [0.12, 1.00] |
| MiniGrid | 12x12 | per operator | 0.02 | 0.20 | 0.25 | 0.67 | 1.00 [1.00, 1.00] |
| MiniGrid | 12x12 | whole task | 0.00 | 0.00 | 0.00 | 0.05 | 0.24 [0.00, 0.67] |
| MiniGrid | 16x16 | per operator | 0.01 | 0.00 | 0.03 | 0.27 | 0.30 [0.00, 1.00] |
| MiniGrid | 16x16 | whole task | 0.00 | 0.00 | 0.00 | 0.02 | 0.12 [0.00, 0.50] |
| MiniGrid | 20x20 | per operator | 0.00 | 0.00 | 0.00 | 0.25 | 0.25 [0.00, 1.00] |
| MiniGrid | 20x20 | whole task | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 [0.00, 0.08] |
| Gold Miner | 8x8 | per operator | 0.00 | 0.06 | 0.12 | 0.59 | 0.51 [0.00, 0.96] |
| Gold Miner | 8x8 | whole task | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| Gold Miner | 10x10 | per operator | 0.00 | 0.00 | 0.00 | 0.00 | 0.03 [0.00, 0.12] |
| Gold Miner | 10x10 | whole task | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| Gold Miner | 12x12 | per operator | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| Gold Miner | 12x12 | whole task | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| Dungeon World | large room | per operator | 0.00 | 0.00 | 0.00 | 0.21 | 0.25 [0.17, 0.42] |
| Dungeon World | large room | whole task | 0.00 | 0.00 | 0.00 | 0.10 | 0.26 [0.00, 0.62] |
| Dungeon World | 3 enemies | per operator | 0.00 | 0.00 | 0.00 | 0.05 | 0.03 [0.00, 0.12] |
| Dungeon World | 3 enemies | whole task | 0.00 | 0.00 | 0.00 | 0.00 | 0.04 [0.00, 0.17] |
| Office | 15x12 | per operator | 0.00 | 0.00 | 0.13 | 0.97 | 0.99 [0.96, 1.00] |
| Office | 15x12 | whole task | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| Office | 18x15 | per operator | 0.00 | 0.02 | 0.01 | 0.84 | 0.99 [0.96, 1.00] |
| Office | 18x15 | whole task | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| Office | 21x18 | per operator | 0.00 | 0.00 | 0.00 | 0.57 | 0.83 [0.50, 1.00] |
| Office | 21x18 | whole task | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |

Mean of the five domains at 1M steps: per operator .55, whole task .24.
