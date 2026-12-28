| operator | safe, with / without | uncovered, with / without | states, with / without | error, with / without | runs |
|---|---|---|---|---|---|
| taxi/pickup | 0.8 / 0.2 | 0.00172 / 0.0103 | 135 / 102 | 1.73 / 1.49 | 5 / 5 |
| taxi/drop | 0.8 / 0 | 0.00259 / 0.0198 | 123 / 62 | 0.045 / 0.122 | 5 / 5 |
| boxworld/pick_key | 0 / 0 | 0.00836 / 0.0247 | 876 / 320 | 0.202 / 0.221 | 5 / 5 |
| boxworld/unlock | 0.4 / 0 | 0.00227 / 0.0833 | 61.2 / 39 | 0.186 / 0.214 | 5 / 5 |
| blocksworld/clear | 1 / 1 | 0 / 0 | 6.2 / 6.25 | 0.117 / 0.0651 | 5 / 4 |
| blocksworld/put_on | 0.4 / 0 | 0.0298 / 0.0555 | 63.8 / 55.2 | 0.0886 / 0.0989 | 5 / 5 |
| hanoi/move_disk | 0.6 / 0.4 | 0.0493 / 0.139 | 44 / 36.4 | 0.196 / 0.265 | 5 / 5 |
| minigrid/pickup | 0 / 0 | 0.0242 / 0.027 | 141 / 103 | 0.176 / 0.177 | 5 / 5 |
| minigrid/unlock | 0 / 0 | 0.0104 / 0.0212 | 221 / 26.6 | 0.111 / 0.29 | 5 / 5 |
| minigrid/reach | 0 / 0 | 0.058 / 0.0757 | 669 / 438 | 0.24 / 0.254 | 5 / 5 |
| dungeon/attack_enemy | 0 / 0 | 0.139 / 0.159 | 208 / 290 | 0.903 / 0.924 | 5 / 5 |
| dungeon/get_key_in_door | 0 / 0 | 0.0685 / 0.149 | 119 / 117 | 0.418 / 0.503 | 5 / 5 |
| office/pickup | 0 / 0 | 0.124 / 0.119 | 156 / 111 | 0.697 / 0.72 | 5 / 5 |
| office/deliver | 0 / 0 | 0.199 / 0.14 | 58.4 / 144 | 0.732 / 0.508 | 5 / 5 |
| craftworld/pick | 0 / 0 | 0.0243 / 0.0224 | 214 / 222 | 0.108 / 0.085 | 5 / 5 |
| craftworld/go_to | 0.6 / 0.8 | 0.00201 / 0.00113 | 124 / 153 | 0.171 / 0.14 | 5 / 5 |
| goldminer/get | 0 / 0 | 0.0158 / 0.0306 | 332 / 179 | 0.11 / 0.219 | 5 / 5 |
| goldminer/reach | 0.4 / 0 | 0.0218 / 0.0378 | 53.2 / 25.4 | 0.117 / 0.152 | 5 / 5 |
| goldminer/mine | 0 / 0 | 0.0787 / 0.181 | 2.31e+03 / 1.46e+03 | 0.265 / 0.304 | 5 / 5 |

taxi/pickup, never-optimal actions also removed: safe 0.8, uncovered 0.000862, states 124, error 0.06
taxi/drop, never-optimal actions also removed: safe 1, uncovered 0, states 128, error 0.0401

safe: with - without = +0.137, 97.5% interval [+0.063, +0.211]
uncovered: with - without = -0.023, 97.5% interval [-0.037, -0.009]
