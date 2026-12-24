How often a proposal run would fall back to PDDL with refinement and pruning (Nick, Dec 24).

A number is the pick's abstract states; none / size are the two reasons to fall back.

| domain | operator | training states | refined: states, unsafe, error | least | few, epsilon 0.01 | few, epsilon 0.05 | few, epsilon 0.1 | few, epsilon 0.2 |
|---|---|---|---|---|---|---|---|---|
| taxi | pickup | 22272 | 232, 0, 0.000 | 128 126 166 none 141 | none none 166 none 141 | 126 126 97 none 85 | 101 95 62 none 85 | 62 95 62 none 80 |
| taxi | drop | 7424 | 232, 0, 0.000 | 51 136 148 172 126 | none none none none none | none 136 136 105 126 | 51 136 136 105 78 | 51 136 74 105 78 |
| boxworld | pick_key | 8208 | 4240, 0, 0.000 | none none none none none | none none none none none | none none none none none | none none none none none | none none none none none |
| boxworld | unlock | 264 | 264, 0, 0.000 | none 99 106 102 147 | none none none none none | none none none none 147 | none none none none 147 | none 84 84 102 84 |
| minigrid | pickup | 1664 | 1396, 0, 0.000 | none none none none none | none none none none none | none none none none none | none none none none none | none none none none none |
| minigrid | unlock | 1657 | 1513, 0, 0.000 | none none none none none | none none none none none | none none none none none | none none none none none | none none none none none |
| minigrid | reach | 13192 | 13121, 0, 0.000 | none none none none none | none none none none none | none none none none none | none none none none none | none none none none none |
| dungeon | attack_enemy | 7584 | 6654, 0, 0.000 | none none none none none | none none none none none | none none none none none | none none none none none | none none none none none |
| dungeon | get_key_in_door | 4213 | 2089, 0, 0.000 | none none none none none | none none none none none | none none none none none | none none none none none | none none none none none |
| office | pickup | 3520 | 3006, 6, 0.007 | none none none none none | none none none none none | none none none none none | none none none none none | none none none none none |
| office | deliver | 3300 | 2634, 0, 0.000 | none none none none none | none none none none none | none none none none none | none none none none none | none none none none none |
| craftworld | pick | 3154 | 3154, 0, 0.000 | none none none none none | none none none none none | none none none none none | none none none none none | none none none none none |
| craftworld | go_to | 639 | 343, 0, 0.000 | 232 199 77 218 68 | none none none 218 none | 190 78 none 218 none | 190 78 none 155 none | 190 46 46 46 68 |
| goldminer | get | 5937 | 5792, 0, 0.001 | none none none none none | none none none none none | none none none none none | none none none none none | none none none none none |
| goldminer | reach | 238 | 238, 0, 0.000 | none none 54 none none | none none none none none | none none none none none | none none none none none | none none 25 none none |
| goldminer | mine | 50420 | 49024, 216, 0.002 | none none none none none | none none none none none | none none none none none | none none none none none | none none none none none |
| blocksworld | clear | 505 | 12, 3, 0.240 | 6 6 6 4 4 | none none none none none | 6 6 6 none none | 6 6 6 none none | 4 4 4 4 4 |
| blocksworld | put_on | 860 | 153, 88, 0.113 | none none none none 75 | none none none none none | none none none none none | none none none none 75 | none none none none 75 |
| hanoi | move_disk | 1570 | 35, 35, 0.547 | none size none none none | none size none none none | none size none none none | none size none none none | none size none none none |
| logistics | load | 832 | 36, 3, 0.000 | 8 8 8 8 8 | 8 8 8 8 8 | 7 6 6 8 6 | 5 5 5 8 5 | 5 5 5 8 5 |
| logistics | deliver | 312 | 18, 0, 0.000 | 4 4 4 4 4 | 4 4 4 4 4 | 4 4 4 4 4 | 4 4 4 4 4 | 4 4 4 4 4 |
| all | | | fall back, of 105 runs: none + size | 69 + 1 | 91 + 1 | 79 + 1 | 77 + 1 | 69 + 1 |
