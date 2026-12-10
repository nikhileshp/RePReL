# Replay-control baselines at N = 10K, 25K, 50K against Ours

Steps and Q-updates (online plus replay) to the first evaluation with success ≥ 0.9, in thousands, median [min–max] over the runs that reached it; `k/10` = runs that reached it. D-FOCI and full state are trained with the segments of the matching Ours run (LLM start, full_state on, same N and seed); at N = 100K the D-FOCI and full-state rows are the stored `exp1/replay_control` runs (segments of 100K over the setting's budget), except Box World D-FOCI, which is the corrected spec (`agent-at(X)` read as `at(agent,X)`) with Ours' 100K split; the stored uncorrected one is listed as `D-FOCI (uncorrected)`. Predictions: `plan/2026-12-10-replay-control-n.md`.

## Taxi, 2 passengers

| method | N | reached | steps to 0.9 (K) | Q-updates to 0.9 (K) | total steps (K) |
|---|---|---|---|---|---|
| Ours, Empty + action start | 10K | 4/10 | 41 [35–46] | 854 [639–1,080] | 126 [120–141] |
| Ours, LLM start | 10K | 5/10 | 46 [35–51] | 643 [356–1,081] | 126 [120–151] |
| Ours, PDDL start | 10K | 10/10 | 26 [25–31] | 334 [326–343] | 121 [120–130] |
| D-FOCI, replay control | 10K | 10/10 | 26 [25–31] | 334 [326–359] | 126 [120–152] |
| Full state, replay control | 10K | 0/10 | — | — | 127 [121–154] |
| Ours, Empty + action start | 25K | 10/10 | 56 [55–76] | 818 [805–835] | 175 [150–176] |
| Ours, LLM start | 25K | 10/10 | 56 [55–76] | 818 [805–835] | 175 [150–201] |
| Ours, PDDL start | 25K | 10/10 | 31 [30–36] | 287 [282–291] | 151 [150–176] |
| D-FOCI, replay control | 25K | 10/10 | 31 [30–36] | 287 [282–299] | 176 [151–202] |
| Full state, replay control | 25K | 0/10 | — | — | 178 [151–204] |
| Ours, Empty + action start | 50K | 10/10 | 63 [55–105] | 569 [555–1,607] | 200 [200–250] |
| Ours, LLM start | 50K | 10/10 | 63 [55–105] | 569 [555–1,607] | 201 [200–251] |
| Ours, PDDL start | 50K | 10/10 | 55 [55–56] | 557 [556–561] | 200 [200–250] |
| D-FOCI, replay control | 50K | 10/10 | 56 [55–57] | 560 [556–572] | 201 [200–252] |
| Full state, replay control | 50K | 0/10 | — | — | 202 [201–254] |
| Ours, Empty + action start | 100K | 10/10 | 106 [105–111] | 1,110 [1,105–1,120] | 300 [300–301] |
| Ours, LLM start | 100K | 10/10 | 106 [105–111] | 1,110 [1,105–1,120] | 300 [300–401] |
| Ours, PDDL start | 100K | 10/10 | 100 [95–105] | 100 [95–1,107] | 300 [300–300] |
| D-FOCI, replay control | 100K | 10/10 | 100 [95–105] | 100 [95–1,107] | 300 [300–300] |
| Full state, replay control | 100K | 0/10 | — | — | 301 [301–302] |

## Taxi, 3 passengers

| method | N | reached | steps to 0.9 (K) | Q-updates to 0.9 (K) | total steps (K) |
|---|---|---|---|---|---|
| Ours, Empty + action start | 10K | 2/10 | 43 [41–45] | 846 [645–1,047] | 125 [120–140] |
| Ours, LLM start | 10K | 4/10 | 39 [36–41] | 646 [638–661] | 130 [120–132] |
| Ours, PDDL start | 10K | 10/10 | 26 [25–36] | 334 [325–647] | 126 [120–131] |
| D-FOCI, replay control | 10K | 10/10 | 26 [25–35] | 335 [325–640] | 131 [120–132] |
| Full state, replay control | 10K | 0/10 | — | — | 131 [120–132] |
| Ours, Empty + action start | 25K | 7/10 | 80 [55–81] | 1,581 [805–1,590] | 175 [150–201] |
| Ours, LLM start | 25K | 8/10 | 58 [55–81] | 814 [805–1,590] | 176 [150–201] |
| Ours, PDDL start | 25K | 10/10 | 36 [30–56] | 295 [284–820] | 151 [150–151] |
| D-FOCI, replay control | 25K | 10/10 | 36 [30–56] | 295 [284–823] | 177 [151–202] |
| Full state, replay control | 25K | 0/10 | — | — | 177 [152–204] |
| Ours, Empty + action start | 50K | 10/10 | 105 [55–106] | 1,606 [555–1,614] | 250 [200–251] |
| Ours, LLM start | 50K | 10/10 | 93 [55–106] | 1,093 [555–1,613] | 250 [200–251] |
| Ours, PDDL start | 50K | 10/10 | 56 [55–56] | 559 [555–563] | 201 [200–201] |
| D-FOCI, replay control | 50K | 10/10 | 56 [55–56] | 559 [555–563] | 251 [200–251] |
| Full state, replay control | 50K | 0/10 | — | — | 252 [201–254] |
| Ours, Empty + action start | 100K | 10/10 | 105 [105–206] | 1,105 [1,105–3,214] | 300 [300–401] |
| Ours, LLM start | 100K | 10/10 | 105 [105–206] | 1,105 [1,105–3,214] | 300 [300–401] |
| Ours, PDDL start | 100K | 10/10 | 105 [100–106] | 1,106 [100–1,109] | 300 [300–300] |
| D-FOCI, replay control | 100K | 10/10 | 105 [100–106] | 1,106 [100–1,109] | 400 [400–401] |
| Full state, replay control | 100K | 0/10 | — | — | 402 [401–402] |

## Office World

| method | N | reached | steps to 0.9 (K) | Q-updates to 0.9 (K) | total steps (K) |
|---|---|---|---|---|---|
| Ours, Empty + action start | 10K | 0/10 | — | — | 120 [120–121] |
| Ours, LLM start | 10K | 10/10 | 15 [15–20] | 117 [115–123] | 120 [120–120] |
| Ours, PDDL start | 10K | 10/10 | 15 [15–20] | 117 [115–123] | 120 [120–121] |
| D-FOCI, replay control | 10K | 10/10 | 15 [15–26] | 119 [117–337] | 121 [120–121] |
| Full state, replay control | 10K | 1/10 | 120 [120–120] | 426 [426–426] | 121 [120–121] |
| Ours, Empty + action start | 25K | 0/10 | — | — | 150 [150–151] |
| Ours, LLM start | 25K | 10/10 | 30 [30–30] | 282 [280–283] | 150 [150–150] |
| Ours, PDDL start | 25K | 10/10 | 30 [30–30] | 281 [280–283] | 150 [150–150] |
| D-FOCI, replay control | 25K | 10/10 | 30 [30–31] | 284 [281–285] | 151 [150–151] |
| Full state, replay control | 25K | 9/10 | 111 [55–136] | 867 [812–897] | 151 [150–151] |
| Ours, Empty + action start | 50K | 0/10 | — | — | 200 [200–201] |
| Ours, LLM start | 50K | 10/10 | 55 [50–55] | 557 [50–558] | 200 [200–200] |
| Ours, PDDL start | 50K | 10/10 | 45 [35–50] | 45 [35–50] | 200 [200–200] |
| D-FOCI, replay control | 50K | 10/10 | 45 [35–50] | 45 [35–50] | 200 [200–201] |
| Full state, replay control | 50K | 10/10 | 115 [80–140] | 1,622 [583–1,645] | 201 [200–201] |
| Ours, Empty + action start | 100K | 0/10 | — | — | 300 [300–301] |
| Ours, LLM start | 100K | 10/10 | 105 [50–105] | 1,105 [50–1,108] | 300 [300–300] |
| Ours, PDDL start | 100K | 10/10 | 45 [35–50] | 45 [35–50] | 300 [300–300] |
| D-FOCI, replay control | 100K | 10/10 | 45 [35–50] | 45 [35–50] | 300 [300–300] |
| Full state, replay control | 100K | 10/10 | 140 [110–180] | 1,141 [1,112–1,181] | 300 [300–300] |

## Box World

| method | N | reached | steps to 0.9 (K) | Q-updates to 0.9 (K) | total steps (K) |
|---|---|---|---|---|---|
| Ours, Empty + action start | 10K | 6/10 | 50 [40–110] | 1,055 [641–1,621] | 140 [140–150] |
| Ours, LLM start | 10K | 8/10 | 45 [35–70] | 1,055 [638–1,077] | 140 [140–161] |
| Ours, PDDL start | 10K | 10/10 | 45 [30–100] | 1,049 [333–1,581] | 140 [140–151] |
| D-FOCI, replay control | 10K | 0/10 | — | — | 141 [141–161] |
| Full state, replay control | 10K | 0/10 | — | — | 141 [140–161] |
| Ours, Empty + action start | 25K | 6/10 | 70 [55–85] | 1,197 [805–1,592] | 200 [200–200] |
| Ours, LLM start | 25K | 9/10 | 70 [50–115] | 823 [302–2,625] | 200 [200–200] |
| Ours, PDDL start | 25K | 10/10 | 68 [55–80] | 820 [807–1,583] | 200 [200–200] |
| D-FOCI, replay control | 25K | 0/10 | — | — | 201 [200–201] |
| Full state, replay control | 25K | 0/10 | — | — | 201 [200–201] |
| Ours, Empty + action start | 50K | 10/10 | 128 [55–225] | 1,630 [557–5,233] | 300 [300–301] |
| Ours, LLM start | 50K | 10/10 | 73 [55–125] | 574 [556–1,629] | 300 [300–300] |
| Ours, PDDL start | 50K | 10/10 | 75 [55–110] | 576 [556–1,613] | 300 [300–300] |
| D-FOCI, replay control | 50K | 0/10 | — | — | 300 [300–301] |
| Full state, replay control | 50K | 0/10 | — | — | 301 [300–301] |
| Ours, Empty + action start | 100K | 10/10 | 123 [105–150] | 1,124 [1,106–1,152] | 500 [500–500] |
| Ours, LLM start | 100K | 10/10 | 110 [105–130] | 1,112 [1,106–1,131] | 500 [500–500] |
| Ours, PDDL start | 100K | 10/10 | 120 [105–145] | 1,121 [1,106–1,146] | 500 [500–500] |
| D-FOCI, replay control | 100K | 1/10 | 411 [411–411] | 10,423 [10,423–10,423] | 500 [500–501] |
| Full state, replay control | 100K | 9/10 | 320 [205–430] | 6,322 [3,208–10,435] | 500 [500–500] |
| D-FOCI (uncorrected), replay control | 100K | 10/10 | 293 [110–410] | 4,796 [1,110–10,414] | 500 [500–500] |

