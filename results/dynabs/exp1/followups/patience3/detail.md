# Patience 3: per-run detail (README 3c)

Definitions in `scripts/dynabs_exp1_patience_detail.py`.

## 1. Missing edges at the end, per run (5 seeds)

| setting | steps per round | cond. | rule | per run: mean | max | total |
|---|---|---|---|---|---|---|
| taxi_p2 | 10,000 | 1b | stop at the first quiet round | 1.6 | 4 | 8 |
| taxi_p2 | 10,000 | 1b | patience 3, cap 10 | 0.0 | 0 | 0 |
| taxi_p2 | 10,000 | 1g | stop at the first quiet round | 1.6 | 4 | 8 |
| taxi_p2 | 10,000 | 1g | patience 3, cap 10 | 0.0 | 0 | 0 |
| taxi_p2 | 25,000 | 1b | stop at the first quiet round | 0.4 | 2 | 2 |
| taxi_p2 | 25,000 | 1b | patience 3, cap 10 | 0.0 | 0 | 0 |
| taxi_p2 | 25,000 | 1g | stop at the first quiet round | 0.4 | 2 | 2 |
| taxi_p2 | 25,000 | 1g | patience 3, cap 10 | 0.0 | 0 | 0 |
| taxi_p3 | 10,000 | 1b | stop at the first quiet round | 3.4 | 4 | 17 |
| taxi_p3 | 10,000 | 1b | patience 3, cap 10 | 2.0 | 4 | 10 |
| taxi_p3 | 10,000 | 1g | stop at the first quiet round | 3.6 | 4 | 18 |
| taxi_p3 | 10,000 | 1g | patience 3, cap 10 | 2.4 | 4 | 12 |
| taxi_p3 | 25,000 | 1b | stop at the first quiet round | 0.8 | 2 | 4 |
| taxi_p3 | 25,000 | 1b | patience 3, cap 10 | 0.4 | 2 | 2 |
| taxi_p3 | 25,000 | 1g | stop at the first quiet round | 0.8 | 2 | 4 |
| taxi_p3 | 25,000 | 1g | patience 3, cap 10 | 0.4 | 2 | 2 |

## 2. Patience 3 (cap 10), per run

| setting | steps per round | cond. | seed | rounds | cap hit | environment steps (rounds + final training) | missing at end | success, fitted |
|---|---|---|---|---|---|---|---|---|
| taxi_p2 | 10,000 | 1b | 3000 | 6 | no | 61,416 + 100,000 = 161,416 | 0 | 0.95 |
| taxi_p2 | 10,000 | 1b | 3001 | 5 | no | 52,571 + 100,000 = 152,571 | 0 | 1.0 |
| taxi_p2 | 10,000 | 1b | 3002 | 5 | no | 51,435 + 100,000 = 151,435 | 0 | 1.0 |
| taxi_p2 | 10,000 | 1b | 3003 | 7 | no | 72,467 + 100,000 = 172,467 | 0 | 1.0 |
| taxi_p2 | 10,000 | 1b | 3004 | 9 | no | 93,715 + 100,000 = 193,715 | 0 | 1.0 |
| taxi_p2 | 10,000 | 1g | 3000 | 6 | no | 61,416 + 100,000 = 161,416 | 0 | 0.95 |
| taxi_p2 | 10,000 | 1g | 3001 | 5 | no | 52,571 + 100,000 = 152,571 | 0 | 1.0 |
| taxi_p2 | 10,000 | 1g | 3002 | 5 | no | 51,435 + 100,000 = 151,435 | 0 | 1.0 |
| taxi_p2 | 10,000 | 1g | 3003 | 7 | no | 72,467 + 100,000 = 172,467 | 0 | 1.0 |
| taxi_p2 | 10,000 | 1g | 3004 | 9 | no | 93,715 + 100,000 = 193,715 | 0 | 1.0 |
| taxi_p2 | 25,000 | 1b | 3000 | 6 | no | 153,234 + 100,000 = 253,234 | 0 | 0.95 |
| taxi_p2 | 25,000 | 1b | 3001 | 4 | no | 101,335 + 100,000 = 201,335 | 0 | 1.0 |
| taxi_p2 | 25,000 | 1b | 3002 | 4 | no | 102,036 + 100,000 = 202,036 | 0 | 1.0 |
| taxi_p2 | 25,000 | 1b | 3003 | 6 | no | 152,439 + 100,000 = 252,439 | 0 | 1.0 |
| taxi_p2 | 25,000 | 1b | 3004 | 5 | no | 126,676 + 100,000 = 226,676 | 0 | 1.0 |
| taxi_p2 | 25,000 | 1g | 3000 | 6 | no | 153,234 + 100,000 = 253,234 | 0 | 0.95 |
| taxi_p2 | 25,000 | 1g | 3001 | 4 | no | 101,335 + 100,000 = 201,335 | 0 | 1.0 |
| taxi_p2 | 25,000 | 1g | 3002 | 4 | no | 102,036 + 100,000 = 202,036 | 0 | 1.0 |
| taxi_p2 | 25,000 | 1g | 3003 | 6 | no | 152,439 + 100,000 = 252,439 | 0 | 1.0 |
| taxi_p2 | 25,000 | 1g | 3004 | 5 | no | 126,676 + 100,000 = 226,676 | 0 | 1.0 |
| taxi_p3 | 10,000 | 1b | 3000 | 6 | no | 60,926 + 100,000 = 160,926 | 2 | 0.0 |
| taxi_p3 | 10,000 | 1b | 3001 | 4 | no | 40,000 + 100,000 = 140,000 | 4 | 0.0 |
| taxi_p3 | 10,000 | 1b | 3002 | 7 | no | 70,876 + 100,000 = 170,876 | 2 | 1.0 |
| taxi_p3 | 10,000 | 1b | 3003 | 5 | no | 51,703 + 100,000 = 151,703 | 2 | 0.0 |
| taxi_p3 | 10,000 | 1b | 3004 | 10 | yes | 100,313 + 100,000 = 200,313 | 0 | 1.0 |
| taxi_p3 | 10,000 | 1g | 3000 | 6 | no | 60,926 + 100,000 = 160,926 | 2 | 0.0 |
| taxi_p3 | 10,000 | 1g | 3001 | 4 | no | 40,000 + 100,000 = 140,000 | 4 | 0.0 |
| taxi_p3 | 10,000 | 1g | 3002 | 4 | no | 40,000 + 100,000 = 140,000 | 4 | 0.0 |
| taxi_p3 | 10,000 | 1g | 3003 | 5 | no | 51,703 + 100,000 = 151,703 | 2 | 0.0 |
| taxi_p3 | 10,000 | 1g | 3004 | 10 | yes | 100,313 + 100,000 = 200,313 | 0 | 1.0 |
| taxi_p3 | 25,000 | 1b | 3000 | 6 | no | 151,645 + 100,000 = 251,645 | 0 | 1.0 |
| taxi_p3 | 25,000 | 1b | 3001 | 8 | no | 202,177 + 100,000 = 302,177 | 0 | 1.0 |
| taxi_p3 | 25,000 | 1b | 3002 | 4 | no | 100,804 + 100,000 = 200,804 | 0 | 1.0 |
| taxi_p3 | 25,000 | 1b | 3003 | 5 | no | 127,264 + 100,000 = 227,264 | 2 | 0.0 |
| taxi_p3 | 25,000 | 1b | 3004 | 6 | no | 151,058 + 100,000 = 251,058 | 0 | 1.0 |
| taxi_p3 | 25,000 | 1g | 3000 | 6 | no | 151,645 + 100,000 = 251,645 | 0 | 1.0 |
| taxi_p3 | 25,000 | 1g | 3001 | 8 | no | 202,177 + 100,000 = 302,177 | 0 | 1.0 |
| taxi_p3 | 25,000 | 1g | 3002 | 4 | no | 100,804 + 100,000 = 200,804 | 0 | 1.0 |
| taxi_p3 | 25,000 | 1g | 3003 | 5 | no | 127,264 + 100,000 = 227,264 | 2 | 0.0 |
| taxi_p3 | 25,000 | 1g | 3004 | 6 | no | 151,058 + 100,000 = 251,058 | 0 | 1.0 |

## 3. Taxi 3 passengers, 10,000 steps per round, patience 3: missing edges

| run | operator | missing edge | rounds | rounds whose log holds a singleton conflict set (first step) |
|---|---|---|---|---|
| 1b_taxi_p3_3000 | pickup | at(P,Location) -> reward | 6 | none |
| 1b_taxi_p3_3000 | pickup | at(P,Location) -> terminated | 6 | none |
| 1b_taxi_p3_3001 | pickup | at(P,Location) -> reward | 4 | none |
| 1b_taxi_p3_3001 | pickup | at(P,Location) -> terminated | 4 | none |
| 1b_taxi_p3_3001 | drop | dest(P,Location) -> reward | 4 | none |
| 1b_taxi_p3_3001 | drop | dest(P,Location) -> terminated | 4 | none |
| 1b_taxi_p3_3002 | pickup | at(P,Location) -> in(P,taxi) | 7 | none |
| 1b_taxi_p3_3002 | pickup | at(P,Location) -> terminated | 7 | none |
| 1b_taxi_p3_3003 | pickup | at(P,Location) -> reward | 5 | none |
| 1b_taxi_p3_3003 | pickup | at(P,Location) -> terminated | 5 | none |
| 1g_taxi_p3_3000 | pickup | at(P,Location) -> reward | 6 | none |
| 1g_taxi_p3_3000 | pickup | at(P,Location) -> terminated | 6 | none |
| 1g_taxi_p3_3001 | pickup | at(P,Location) -> reward | 4 | none |
| 1g_taxi_p3_3001 | pickup | at(P,Location) -> terminated | 4 | none |
| 1g_taxi_p3_3001 | drop | dest(P,Location) -> reward | 4 | none |
| 1g_taxi_p3_3001 | drop | dest(P,Location) -> terminated | 4 | none |
| 1g_taxi_p3_3002 | pickup | at(P,Location) -> reward | 4 | none |
| 1g_taxi_p3_3002 | pickup | at(P,Location) -> terminated | 4 | none |
| 1g_taxi_p3_3002 | drop | dest(P,Location) -> reward | 4 | none |
| 1g_taxi_p3_3002 | drop | dest(P,Location) -> terminated | 4 | none |
| 1g_taxi_p3_3003 | pickup | at(P,Location) -> reward | 5 | none |
| 1g_taxi_p3_3003 | pickup | at(P,Location) -> terminated | 5 | none |

Per round of the same runs: (ground state, action) pairs in scope / new / completions.

| run | operator | per round |
|---|---|---|
| 1b_taxi_p3_3000 (missing 2) | pickup | r0: 1,264 / 1,264 / 10; r1: 2,123 / 1,148 / 12; r2: 1,284 / 137 / 17; r3: 1,810 / 217 / 13; r4: 2,066 / 217 / 13; r5: 1,761 / 19 / 16 |
| 1b_taxi_p3_3000 (missing 2) | drop | r0: 1,548 / 1,548 / 1; r1: 1,742 / 600 / 4; r2: 2,040 / 565 / 11; r3: 2,167 / 260 / 7; r4: 1,963 / 44 / 10; r5: 2,574 / 270 / 10 |
| 1b_taxi_p3_3001 (missing 4) | pickup | r0: 1,786 / 1,786 / 7; r1: 1,158 / 259 / 14; r2: 1,238 / 107 / 13; r3: 1,878 / 387 / 13 |
| 1b_taxi_p3_3001 (missing 4) | drop | r0: 882 / 882 / 1; r1: 2,245 / 1,617 / 4; r2: 2,001 / 428 / 5; r3: 1,696 / 118 / 5 |
| 1b_taxi_p3_3002 (missing 2) | pickup | r0: 1,792 / 1,792 / 9; r1: 1,537 / 400 / 16; r2: 938 / 60 / 14; r3: 1,007 / 29 / 12; r4: 1,651 / 157 / 16; r5: 1,474 / 25 / 15; r6: 2,319 / 514 / 16 |
| 1b_taxi_p3_3002 (missing 2) | drop | r0: 1,330 / 1,330 / 1; r1: 1,686 / 760 / 9; r2: 2,334 / 707 / 4; r3: 1,934 / 84 / 5; r4: 2,779 / 525 / 8; r5: 2,780 / 196 / 9; r6: 2,640 / 29 / 9 |
| 1b_taxi_p3_3003 (missing 2) | pickup | r0: 1,413 / 1,413 / 9; r1: 1,038 / 265 / 10; r2: 1,375 / 429 / 19; r3: 895 / 24 / 19; r4: 2,135 / 729 / 19 |
| 1b_taxi_p3_3003 (missing 2) | drop | r0: 1,667 / 1,667 / 0; r1: 1,939 / 534 / 2; r2: 3,395 / 1,655 / 13; r3: 3,336 / 536 / 13; r4: 2,433 / 68 / 15 |
| 1b_taxi_p3_3004 (missing 0) | pickup | r0: 1,572 / 1,572 / 9; r1: 1,090 / 287 / 11; r2: 1,377 / 159 / 13; r3: 1,234 / 34 / 13; r4: 1,416 / 91 / 14; r5: 1,269 / 3 / 12; r6: 1,515 / 224 / 19; r7: 1,384 / 27 / 16; r8: 1,682 / 86 / 16; r9: 1,304 / 0 / 16 |
| 1b_taxi_p3_3004 (missing 0) | drop | r0: 1,337 / 1,337 / 0; r1: 1,846 / 826 / 1; r2: 2,120 / 351 / 3; r3: 1,816 / 39 / 4; r4: 1,974 / 82 / 7; r5: 2,598 / 479 / 6; r6: 2,665 / 326 / 13; r7: 2,881 / 136 / 9; r8: 2,574 / 16 / 9; r9: 2,896 / 162 / 9 |
| 1g_taxi_p3_3000 (missing 2) | pickup | r0: 1,264 / 1,264 / 10; r1: 2,123 / 1,148 / 12; r2: 1,284 / 137 / 17; r3: 1,810 / 217 / 13; r4: 2,066 / 217 / 13; r5: 1,761 / 19 / 16 |
| 1g_taxi_p3_3000 (missing 2) | drop | r0: 1,548 / 1,548 / 1; r1: 1,742 / 600 / 4; r2: 2,040 / 565 / 11; r3: 2,167 / 260 / 7; r4: 1,963 / 44 / 10; r5: 2,574 / 270 / 10 |
| 1g_taxi_p3_3001 (missing 4) | pickup | r0: 1,786 / 1,786 / 7; r1: 1,158 / 259 / 14; r2: 1,238 / 107 / 13; r3: 1,878 / 387 / 13 |
| 1g_taxi_p3_3001 (missing 4) | drop | r0: 882 / 882 / 1; r1: 2,245 / 1,617 / 4; r2: 2,001 / 428 / 5; r3: 1,696 / 118 / 5 |
| 1g_taxi_p3_3002 (missing 4) | pickup | r0: 1,792 / 1,792 / 9; r1: 1,291 / 271 / 14; r2: 1,172 / 83 / 15; r3: 832 / 23 / 10 |
| 1g_taxi_p3_3002 (missing 4) | drop | r0: 1,330 / 1,330 / 1; r1: 1,476 / 630 / 9; r2: 2,198 / 724 / 6; r3: 1,581 / 41 / 3 |
| 1g_taxi_p3_3003 (missing 2) | pickup | r0: 1,413 / 1,413 / 9; r1: 1,038 / 265 / 10; r2: 1,375 / 429 / 19; r3: 895 / 24 / 19; r4: 2,135 / 729 / 19 |
| 1g_taxi_p3_3003 (missing 2) | drop | r0: 1,667 / 1,667 / 0; r1: 1,939 / 534 / 2; r2: 3,395 / 1,655 / 13; r3: 3,336 / 536 / 13; r4: 2,433 / 68 / 15 |
| 1g_taxi_p3_3004 (missing 0) | pickup | r0: 1,572 / 1,572 / 9; r1: 1,090 / 287 / 11; r2: 1,377 / 159 / 13; r3: 1,234 / 34 / 13; r4: 1,416 / 91 / 14; r5: 1,269 / 3 / 12; r6: 1,515 / 224 / 19; r7: 1,384 / 27 / 16; r8: 1,682 / 86 / 16; r9: 1,304 / 0 / 16 |
| 1g_taxi_p3_3004 (missing 0) | drop | r0: 1,337 / 1,337 / 0; r1: 1,846 / 826 / 1; r2: 2,120 / 351 / 3; r3: 1,816 / 39 / 4; r4: 1,974 / 82 / 7; r5: 2,598 / 479 / 6; r6: 2,665 / 326 / 13; r7: 2,881 / 136 / 9; r8: 2,574 / 16 / 9; r9: 2,896 / 162 / 9 |
