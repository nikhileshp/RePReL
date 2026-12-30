| Domain | Operator | safe | ours works | other works | none works | undecided | States our policy always solves | Success of our policy on training states | Policies tested, median (most) | Verification steps, median (most) |
|---|---|---|---|---|---|---|---|---|---|---|
| boxworld | pick_key | 0 | 0 | 0 | 60 | 0 | 0.78 | 0.91 | 1 (2) | 13,057 (24,176) |
| boxworld | unlock | 0 | 0 | 0 | 60 | 0 | 0.65 | 0.85 | 1 (1) | 437 (494) |
| craftworld | go_to | 0 | 0 | 0 | 60 | 0 | 0.92 | 0.97 | 1 (1) | 1,026 (1,026) |
| craftworld | pick | 0 | 0 | 0 | 60 | 0 | 0.77 | 0.93 | 1 (2) | 4,767 (8,320) |
| dungeon | attack_enemy | 0 | 0 | 0 | 56 | 0 | 0.66 | 0.71 | 1 (2) | 10,496 (24,259) |
| dungeon | get_key_in_door | 0 | 0 | 0 | 60 | 0 | 0.85 | 0.89 | 1 (2) | 5,965 (12,402) |
| goldminer | get | 0 | 0 | 0 | 59 | 0 | 0.90 | 0.96 | 1 (1) | 7,322 (11,738) |
| goldminer | mine | 0 | 0 | 0 | 60 | 0 | 0.70 | 0.86 | 2 (2) | 136,596 (226,090) |
| goldminer | reach | 0 | 54 | 5 | 1 | 0 | 0.99 | 1.00 | 1 (2) | 326 (699) |
| minigrid | pickup | 0 | 0 | 0 | 60 | 0 | 0.58 | 0.85 | 1 (1) | 1,967 (2,704) |
| minigrid | reach | 0 | 0 | 0 | 60 | 0 | 0.54 | 0.80 | 1 (2) | 15,866 (37,297) |
| minigrid | unlock | 0 | 0 | 0 | 60 | 0 | 0.45 | 0.90 | 1 (1) | 2,157 (2,707) |
| office | deliver | 0 | 51 | 3 | 6 | 0 | 0.91 | 0.96 | 1 (2) | 4,831 (8,977) |
| office | pickup | 0 | 54 | 3 | 3 | 0 | 0.94 | 0.95 | 1 (3) | 5,175 (14,819) |
| taxi | drop | 50 | 0 | 0 | 10 | 0 | 0.84 | 0.84 | 1 (1) | 10,368 (10,752) |
| taxi | pickup | 47 | 10 | 0 | 3 | 0 | 0.95 | 0.96 | 1 (2) | 31,104 (59,232) |

Mean success on the validation maps, one operator alone

| Domain | safe | ours works | other works | none works | undecided |
|---|---|---|---|---|---|
| boxworld |  |  |  | 0.83 (120) |  |
| craftworld |  |  |  | 0.83 (120) |  |
| dungeon |  |  |  | 0.83 (116) |  |
| goldminer |  | 0.90 (54) | 0.33 (5) | 0.80 (120) |  |
| minigrid |  |  |  | 0.80 (180) |  |
| office |  | 0.99 (105) | 0.43 (6) | 0.57 (9) |  |
| taxi | 1.00 (97) | 1.00 (10) |  | 0.03 (13) |  |
