# Step 0: usable states per budget

Dec 30, 2026. No LLM call and no success score. Five runs per budget, one log for all operators, .9 of the budget.
Made by `python -m reprel.rddl.sample_efficiency table`; per run in `logs/<domain>/<budget>/run<r>/summary.json`.
"Right optimal actions": share of kept states whose learned Q has exactly the exact solver's optimal actions.
Not checked for CraftWorld (memory) and for 3M steps (time).

| Domain | Operator | Budget | Kept at 3 steps, five runs | Kept | Rule relaxed | Right optimal actions |
|---|---|---|---|---|---|---|
| goldminer | get | 100k | 591, 619, 589, 646, 671 | 591, 619, 589, 646, 671 | 0 of 5 | 0.994 to 0.998 |
| goldminer | get | 300k | 2,115, 2,396, 2,141, 2,128, 2,361 | 2,115, 2,396, 2,141, 2,128, 2,361 | 0 of 5 | 0.990 to 0.995 |
| goldminer | get | 1000k | 5,493, 5,519, 5,424, 5,692, 5,563 | 5,493, 5,519, 5,424, 5,692, 5,563 | 0 of 5 | 0.990 to 0.992 |
| goldminer | get | 3000k | 10,168, 10,297, 10,528, 10,625, 10,508 | 10,168, 10,297, 10,528, 10,625, 10,508 | 0 of 5 | not checked |
| goldminer | reach | 100k | 55, 49, 52, 58, 55 | 55, 141, 52, 58, 55 | 1 of 5 | 0.845 to 0.964 |
| goldminer | reach | 300k | 103, 99, 101, 95, 99 | 103, 99, 101, 95, 99 | 0 of 5 | 0.942 to 0.960 |
| goldminer | reach | 1000k | 228, 212, 222, 214, 219 | 228, 212, 222, 214, 219 | 0 of 5 | 0.952 to 0.981 |
| goldminer | reach | 3000k | 366, 353, 360, 341, 360 | 366, 353, 360, 341, 360 | 0 of 5 | not checked |
| goldminer | mine | 100k | 1,197, 1,182, 1,201, 1,176, 1,194 | 1,197, 1,182, 1,201, 1,176, 1,194 | 0 of 5 | 0.910 to 0.950 |
| goldminer | mine | 300k | 6,837, 6,712, 6,962, 6,843, 6,602 | 6,837, 6,712, 6,962, 6,843, 6,602 | 0 of 5 | 0.899 to 0.915 |
| goldminer | mine | 1000k | 23,781, 23,542, 24,320, 24,169, 23,417 | 23,781, 23,542, 24,320, 24,169, 23,417 | 0 of 5 | 0.901 to 0.917 |
| goldminer | mine | 3000k | 47,204, 48,114, 46,581, 48,284, 47,007 | 47,204, 48,114, 46,581, 48,284, 47,007 | 0 of 5 | not checked |
| craftworld | pick | 100k | 2,038, 2,010, 2,008, 1,959, 2,056 | 2,038, 2,010, 2,008, 1,959, 2,056 | 0 of 5 | not checked |
| craftworld | pick | 300k | 5,135, 4,743, 4,719, 5,001, 4,837 | 5,135, 4,743, 4,719, 5,001, 4,837 | 0 of 5 | not checked |
| craftworld | pick | 1000k | 7,215, 7,331, 7,482, 7,410, 7,479 | 7,215, 7,331, 7,482, 7,410, 7,479 | 0 of 5 | not checked |
| craftworld | pick | 3000k | 9,661, 9,380, 9,651, 10,161, 9,315 | 9,661, 9,380, 9,651, 10,161, 9,315 | 0 of 5 | not checked |
| craftworld | go_to | 100k | 112, 112, 105, 103, 121 | 112, 112, 105, 103, 121 | 0 of 5 | not checked |
| craftworld | go_to | 300k | 377, 337, 346, 336, 346 | 377, 337, 346, 336, 346 | 0 of 5 | not checked |
| craftworld | go_to | 1000k | 519, 527, 540, 491, 514 | 519, 527, 540, 491, 514 | 0 of 5 | not checked |
| craftworld | go_to | 3000k | 647, 666, 641, 632, 672 | 647, 666, 641, 632, 672 | 0 of 5 | not checked |

For comparison, the data of the main runs (one log per operator, 5M and 13M steps): get 5,937 (.990), reach 238 (.958),
mine 50,420 (.934); pick 3,154 (.995), go_to 639 (1.000), pick from fewer maps than here.
