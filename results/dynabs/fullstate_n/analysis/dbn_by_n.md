# Final DBNs across iteration sizes N, full_state on and off

Script: `scripts/dynabs_fullstate_n_dbn.py` (its docstring defines every count). Median [min–max] over 10 seeds. One iteration = one batch of N environment steps followed by one refinement. The 100K `on` cells are the stored Table 2 runs. Answer key: Taxi and Office only; every edge of the final DBN except action edges.

## full_state on

### Refinement effort, final DBN and correctness (full_state on)

| setting | start | N | iterations | added | removed | changed by switch | stop | in-scope edges | key missing | key not needed | D-FOCI recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Taxi 2p | Empty + action | 10K | 2 [2–4] | 9 [3–13] | 0 [0–0] | 0 [0–0] | no_change 10 | 9 [3–13] | 13 [9–19] | 0 [0–0] | 0.10 [0.05–0.20] |
| Taxi 2p | Empty + action | 25K | 3 [2–3] | 13 [13–13] | 0 [0–0] | 0 [0–0] | no_change 10 | 13 [13–13] | 9 [9–9] | 0 [0–0] | 0.20 [0.20–0.20] |
| Taxi 2p | Empty + action | 50K | 2 [2–3] | 13 [13–13] | 0 [0–0] | 0 [0–0] | no_change 10 | 13 [13–13] | 9 [9–9] | 0 [0–0] | 0.20 [0.20–0.20] |
| Taxi 2p | Empty + action | 100K | 2 [2–2] | 13 [13–13] | 0 [0–0] | 0 [0–0] | no_change 10 | 13 [13–13] | 9 [9–9] | 0 [0–0] | 0.20 [0.20–0.20] |
| Taxi 2p | Ours | 10K | 2 [2–5] | 12 [4–16] | 0 [0–11] | 0 [0–27] | no_change 10 | 12 [3–16] | 6 [3–12] | 6 [3–9] | 0.70 [0.65–0.75] |
| Taxi 2p | Ours | 25K | 3 [2–4] | 16 [15–17] | 0 [0–2] | 1 [0–24] | no_change 10 | 13 [13–13] | 3 [3–3] | 5 [3–5] | 0.70 [0.70–0.70] |
| Taxi 2p | Ours | 50K | 2 [2–3] | 16 [16–16] | 0 [0–2] | 0 [0–3] | no_change 10 | 13 [13–13] | 3 [3–3] | 5 [3–5] | 0.70 [0.70–0.70] |
| Taxi 2p | Ours | 100K | 2 [2–3] | 16 [16–16] | 0 [0–6] | 0 [0–7] | no_change 10 | 13 [13–13] | 3 [3–3] | 4 [3–5] | 0.70 [0.70–0.70] |
| Taxi 2p | PDDL | 10K | 2 [2–3] | 1 [1–1] | 15 [15–22] | 0 [0–0] | no_change 10 | 19 [13–19] | 1 [1–1] | 7 [3–7] | 0.80 [0.70–0.80] |
| Taxi 2p | PDDL | 25K | 2 [2–3] | 1 [1–1] | 15 [15–22] | 0 [0–0] | no_change 10 | 19 [13–19] | 1 [1–1] | 7 [3–7] | 0.80 [0.70–0.80] |
| Taxi 2p | PDDL | 50K | 2 [2–3] | 1 [1–1] | 15 [15–22] | 0 [0–0] | no_change 10 | 19 [13–19] | 1 [1–1] | 7 [3–7] | 0.80 [0.70–0.80] |
| Taxi 2p | PDDL | 100K | 2 [2–2] | 1 [1–1] | 15 [15–15] | 0 [0–0] | no_change 10 | 19 [19–19] | 1 [1–1] | 7 [7–7] | 0.80 [0.80–0.80] |
| Taxi 3p | Empty + action | 10K | 2 [2–4] | 6 [3–13] | 0 [0–0] | 0 [0–0] | no_change 10 | 6 [3–13] | 16 [9–19] | 0 [0–0] | 0.10 [0.05–0.20] |
| Taxi 3p | Empty + action | 25K | 3 [2–4] | 13 [9–13] | 0 [0–0] | 0 [0–0] | no_change 10 | 13 [9–13] | 9 [9–13] | 0 [0–0] | 0.20 [0.10–0.20] |
| Taxi 3p | Empty + action | 50K | 3 [2–3] | 13 [13–13] | 0 [0–0] | 0 [0–0] | no_change 10 | 13 [13–13] | 9 [9–9] | 0 [0–0] | 0.20 [0.20–0.20] |
| Taxi 3p | Empty + action | 100K | 2 [2–3] | 13 [13–13] | 0 [0–0] | 0 [0–0] | no_change 10 | 13 [13–13] | 9 [9–9] | 0 [0–0] | 0.20 [0.20–0.20] |
| Taxi 3p | Ours | 10K | 3 [2–3] | 10 [4–16] | 0 [0–8] | 0 [0–17] | no_change 10 | 10 [3–16] | 8 [3–12] | 6 [4–9] | 0.70 [0.65–0.75] |
| Taxi 3p | Ours | 25K | 3 [2–4] | 16 [11–17] | 0 [0–1] | 1 [0–24] | no_change 10 | 13 [9–13] | 3 [3–8] | 5 [4–9] | 0.70 [0.65–0.70] |
| Taxi 3p | Ours | 50K | 3 [2–3] | 16 [15–17] | 0 [0–1] | 1 [0–24] | no_change 10 | 13 [13–13] | 3 [3–3] | 5 [4–5] | 0.70 [0.70–0.70] |
| Taxi 3p | Ours | 100K | 2 [2–3] | 16 [16–16] | 0 [0–0] | 0 [0–1] | no_change 10 | 13 [13–13] | 3 [3–3] | 5 [4–5] | 0.70 [0.70–0.70] |
| Taxi 3p | PDDL | 10K | 2 [2–3] | 1 [1–1] | 15 [15–22] | 0 [0–0] | no_change 10 | 19 [13–19] | 1 [1–1] | 7 [5–7] | 0.80 [0.75–0.80] |
| Taxi 3p | PDDL | 25K | 2 [2–2] | 1 [1–1] | 15 [15–15] | 0 [0–0] | no_change 10 | 19 [19–19] | 1 [1–1] | 7 [7–7] | 0.80 [0.80–0.80] |
| Taxi 3p | PDDL | 50K | 2 [2–2] | 1 [1–1] | 15 [15–15] | 0 [0–0] | no_change 10 | 19 [19–19] | 1 [1–1] | 7 [7–7] | 0.80 [0.80–0.80] |
| Taxi 3p | PDDL | 100K | 2 [2–2] | 1 [1–1] | 15 [15–15] | 0 [0–0] | no_change 10 | 19 [19–19] | 1 [1–1] | 7 [7–7] | 0.80 [0.80–0.80] |
| Office | Empty + action | 10K | 2 [2–2] | 6 [6–6] | 0 [0–0] | 0 [0–0] | no_change 10 | 6 [6–6] | 17 [17–17] | 0 [0–0] | 0.12 [0.12–0.12] |
| Office | Empty + action | 25K | 2 [2–2] | 6 [6–6] | 0 [0–0] | 0 [0–0] | no_change 10 | 6 [6–6] | 17 [17–17] | 0 [0–0] | 0.12 [0.12–0.12] |
| Office | Empty + action | 50K | 2 [2–2] | 6 [6–6] | 0 [0–0] | 0 [0–0] | no_change 10 | 6 [6–6] | 17 [17–17] | 0 [0–0] | 0.12 [0.12–0.12] |
| Office | Empty + action | 100K | 2 [2–2] | 6 [6–6] | 0 [0–0] | 0 [0–0] | no_change 10 | 6 [6–6] | 17 [17–17] | 0 [0–0] | 0.12 [0.12–0.12] |
| Office | Ours | 10K | 2 [2–2] | 3 [3–4] | 12 [11–16] | 15 [10–27] | no_change 10 | 10 [10–12] | 10 [10–11] | 5 [5–6] | 0.71 [0.71–0.82] |
| Office | Ours | 25K | 2 [2–2] | 3 [3–4] | 12 [11–16] | 15 [10–27] | no_change 10 | 10 [10–12] | 10 [10–11] | 5 [5–6] | 0.71 [0.71–0.82] |
| Office | Ours | 50K | 2 [2–2] | 3 [3–4] | 12 [11–16] | 15 [10–27] | no_change 10 | 10 [10–12] | 10 [10–11] | 5 [5–6] | 0.71 [0.71–0.82] |
| Office | Ours | 100K | 2 [2–2] | 3 [3–4] | 12 [11–16] | 15 [10–27] | no_change 10 | 10 [10–12] | 10 [10–11] | 5 [5–6] | 0.71 [0.71–0.82] |
| Office | PDDL | 10K | 2 [2–2] | 0 [0–0] | 15 [15–15] | 0 [0–0] | no_change 10 | 11 [11–11] | 11 [11–11] | 8 [8–8] | 0.71 [0.71–0.71] |
| Office | PDDL | 25K | 2 [2–2] | 0 [0–0] | 15 [15–15] | 0 [0–0] | no_change 10 | 11 [11–11] | 11 [11–11] | 8 [8–8] | 0.71 [0.71–0.71] |
| Office | PDDL | 50K | 2 [2–2] | 0 [0–0] | 15 [15–15] | 0 [0–0] | no_change 10 | 11 [11–11] | 11 [11–11] | 8 [8–8] | 0.71 [0.71–0.71] |
| Office | PDDL | 100K | 2 [2–2] | 0 [0–0] | 15 [15–15] | 0 [0–0] | no_change 10 | 11 [11–11] | 11 [11–11] | 8 [8–8] | 0.71 [0.71–0.71] |
| Office, random items | Empty + action | 10K | 2 [2–2] | 6 [6–6] | 0 [0–0] | 0 [0–0] | no_change 10 | 6 [6–6] | 17 [17–17] | 0 [0–0] | 0.12 [0.12–0.12] |
| Office, random items | Empty + action | 25K | 2 [2–2] | 6 [6–6] | 0 [0–0] | 0 [0–0] | no_change 10 | 6 [6–6] | 17 [17–17] | 0 [0–0] | 0.12 [0.12–0.12] |
| Office, random items | Empty + action | 50K | 2 [2–2] | 6 [6–6] | 0 [0–0] | 0 [0–0] | no_change 10 | 6 [6–6] | 17 [17–17] | 0 [0–0] | 0.12 [0.12–0.12] |
| Office, random items | Empty + action | 100K | 2 [2–2] | 6 [6–6] | 0 [0–0] | 0 [0–0] | no_change 10 | 6 [6–6] | 17 [17–17] | 0 [0–0] | 0.12 [0.12–0.12] |
| Office, random items | Ours | 10K | 2 [2–2] | 3 [3–4] | 12 [11–16] | 15 [10–27] | no_change 10 | 10 [10–12] | 10 [10–11] | 5 [5–6] | 0.71 [0.71–0.82] |
| Office, random items | Ours | 25K | 2 [2–2] | 3 [3–4] | 12 [11–16] | 15 [10–27] | no_change 10 | 10 [10–12] | 10 [10–11] | 5 [5–6] | 0.71 [0.71–0.82] |
| Office, random items | Ours | 50K | 2 [2–2] | 3 [3–4] | 12 [11–16] | 15 [10–27] | no_change 10 | 10 [10–12] | 10 [10–11] | 5 [5–6] | 0.71 [0.71–0.82] |
| Office, random items | Ours | 100K | 2 [2–2] | 3 [3–4] | 12 [11–16] | 15 [10–27] | no_change 10 | 10 [10–12] | 10 [10–11] | 5 [5–6] | 0.71 [0.71–0.82] |
| Office, random items | PDDL | 10K | 2 [2–2] | 0 [0–0] | 15 [15–15] | 0 [0–0] | no_change 10 | 11 [11–11] | 11 [11–11] | 8 [8–8] | 0.71 [0.71–0.71] |
| Office, random items | PDDL | 25K | 2 [2–2] | 0 [0–0] | 15 [15–15] | 0 [0–0] | no_change 10 | 11 [11–11] | 11 [11–11] | 8 [8–8] | 0.71 [0.71–0.71] |
| Office, random items | PDDL | 50K | 2 [2–2] | 0 [0–0] | 15 [15–15] | 0 [0–0] | no_change 10 | 11 [11–11] | 11 [11–11] | 8 [8–8] | 0.71 [0.71–0.71] |
| Office, random items | PDDL | 100K | 2 [2–2] | 0 [0–0] | 15 [15–15] | 0 [0–0] | no_change 10 | 11 [11–11] | 11 [11–11] | 8 [8–8] | 0.71 [0.71–0.71] |
| Box World | Empty + action | 10K | 4 [4–5] | 16 [14–21] | 0 [0–0] | 0 [0–0] | no_change 10 | 16 [14–21] | — | — | 0.00 [0.00–0.00] |
| Box World | Empty + action | 25K | 4 [4–4] | 16 [15–20] | 0 [0–0] | 0 [0–0] | no_change 10 | 16 [15–20] | — | — | 0.00 [0.00–0.00] |
| Box World | Empty + action | 50K | 4 [4–4] | 14 [14–16] | 0 [0–0] | 0 [0–0] | no_change 10 | 14 [14–16] | — | — | 0.00 [0.00–0.00] |
| Box World | Empty + action | 100K | 4 [4–4] | 14 [12–14] | 0 [0–0] | 0 [0–0] | no_change 10 | 14 [12–14] | — | — | 0.00 [0.00–0.00] |
| Box World | Ours | 10K | 4 [4–6] | 20 [17–26] | 13 [8–16] | 6 [0–23] | no_change 10 | 20 [19–27] | — | — | 0.36 [0.28–0.44] |
| Box World | Ours | 25K | 4 [4–4] | 22 [18–29] | 14 [12–16] | 8 [3–16] | no_change 10 | 21 [17–28] | — | — | 0.33 [0.28–0.44] |
| Box World | Ours | 50K | 4 [4–4] | 21 [15–29] | 15 [12–16] | 6 [0–16] | no_change 10 | 18 [15–28] | — | — | 0.33 [0.22–0.44] |
| Box World | Ours | 100K | 4 [4–4] | 20 [15–24] | 14 [12–16] | 6 [0–16] | no_change 10 | 18 [14–23] | — | — | 0.31 [0.22–0.39] |
| Box World | PDDL | 10K | 4 [4–5] | 16 [11–20] | 31 [31–33] | 0 [0–0] | no_change 10 | 18 [14–23] | — | — | 0.19 [0.17–0.22] |
| Box World | PDDL | 25K | 4 [4–4] | 15 [11–20] | 31 [31–31] | 0 [0–0] | no_change 10 | 18 [14–23] | — | — | 0.17 [0.17–0.22] |
| Box World | PDDL | 50K | 4 [4–4] | 13 [11–20] | 31 [31–31] | 0 [0–0] | no_change 10 | 16 [14–23] | — | — | 0.17 [0.17–0.22] |
| Box World | PDDL | 100K | 4 [4–4] | 11 [11–16] | 31 [31–31] | 0 [0–0] | no_change 10 | 14 [14–19] | — | — | 0.17 [0.17–0.22] |

### Final φ per operator, most common over the 10 seeds (full_state on)

| setting | start | N | operator | most common final φ | seeds | distinct φ |
|---|---|---|---|---|---|---|
| Taxi 2p | Empty + action | 10K | pickup | {at(taxi,Location)} | 6/10 | 2 |
| Taxi 2p | Empty + action | 10K | drop | {at(taxi,Location), dest(P,Location)} | 7/10 | 3 |
| Taxi 2p | Empty + action | 25K | pickup | {at(P,Location), at(taxi,Location)} | 10/10 | 1 |
| Taxi 2p | Empty + action | 25K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | Empty + action | 50K | pickup | {at(P,Location), at(taxi,Location)} | 10/10 | 1 |
| Taxi 2p | Empty + action | 50K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | Empty + action | 100K | pickup | {at(P,Location), at(taxi,Location)} | 10/10 | 1 |
| Taxi 2p | Empty + action | 100K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | Ours | 10K | pickup | {at(taxi,Location)} | 5/10 | 3 |
| Taxi 2p | Ours | 10K | drop | {at(taxi,Location), dest(P,Location)} | 7/10 | 3 |
| Taxi 2p | Ours | 25K | pickup | {at(P,Location), at(taxi,Location)} | 10/10 | 1 |
| Taxi 2p | Ours | 25K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | Ours | 50K | pickup | {at(P,Location), at(taxi,Location)} | 10/10 | 1 |
| Taxi 2p | Ours | 50K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | Ours | 100K | pickup | {at(P,Location), at(taxi,Location)} | 10/10 | 1 |
| Taxi 2p | Ours | 100K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | PDDL | 10K | pickup | {at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)} | 8/10 | 2 |
| Taxi 2p | PDDL | 10K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | PDDL | 25K | pickup | {at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)} | 8/10 | 2 |
| Taxi 2p | PDDL | 25K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | PDDL | 50K | pickup | {at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)} | 7/10 | 2 |
| Taxi 2p | PDDL | 50K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | PDDL | 100K | pickup | {at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)} | 10/10 | 1 |
| Taxi 2p | PDDL | 100K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Empty + action | 10K | pickup | {at(taxi,Location)} | 8/10 | 2 |
| Taxi 3p | Empty + action | 10K | drop | {at(taxi,Location)} | 5/10 | 3 |
| Taxi 3p | Empty + action | 25K | pickup | {at(P,Location), at(taxi,Location)} | 7/10 | 2 |
| Taxi 3p | Empty + action | 25K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Empty + action | 50K | pickup | {at(P,Location), at(taxi,Location)} | 10/10 | 1 |
| Taxi 3p | Empty + action | 50K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Empty + action | 100K | pickup | {at(P,Location), at(taxi,Location)} | 10/10 | 1 |
| Taxi 3p | Empty + action | 100K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Ours | 10K | pickup | {at(taxi,Location)} | 6/10 | 3 |
| Taxi 3p | Ours | 10K | drop | {at(taxi,Location), dest(P,Location)} | 6/10 | 3 |
| Taxi 3p | Ours | 25K | pickup | {at(P,Location), at(taxi,Location)} | 8/10 | 2 |
| Taxi 3p | Ours | 25K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Ours | 50K | pickup | {at(P,Location), at(taxi,Location)} | 10/10 | 1 |
| Taxi 3p | Ours | 50K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Ours | 100K | pickup | {at(P,Location), at(taxi,Location)} | 10/10 | 1 |
| Taxi 3p | Ours | 100K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | PDDL | 10K | pickup | {at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)} | 9/10 | 2 |
| Taxi 3p | PDDL | 10K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | PDDL | 25K | pickup | {at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)} | 10/10 | 1 |
| Taxi 3p | PDDL | 25K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | PDDL | 50K | pickup | {at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)} | 10/10 | 1 |
| Taxi 3p | PDDL | 50K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | PDDL | 100K | pickup | {at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)} | 10/10 | 1 |
| Taxi 3p | PDDL | 100K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Office | Empty + action | 10K | pickup | {at(agent,Location)} | 10/10 | 1 |
| Office | Empty + action | 10K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | Empty + action | 25K | pickup | {at(agent,Location)} | 10/10 | 1 |
| Office | Empty + action | 25K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | Empty + action | 50K | pickup | {at(agent,Location)} | 10/10 | 1 |
| Office | Empty + action | 50K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | Empty + action | 100K | pickup | {at(agent,Location)} | 10/10 | 1 |
| Office | Empty + action | 100K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | Ours | 10K | pickup | {at(X,Location), at(agent,Location), with(X)} | 7/10 | 2 |
| Office | Ours | 10K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | Ours | 25K | pickup | {at(X,Location), at(agent,Location), with(X)} | 7/10 | 2 |
| Office | Ours | 25K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | Ours | 50K | pickup | {at(X,Location), at(agent,Location), with(X)} | 7/10 | 2 |
| Office | Ours | 50K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | Ours | 100K | pickup | {at(X,Location), at(agent,Location), with(X)} | 7/10 | 2 |
| Office | Ours | 100K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | PDDL | 10K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office | PDDL | 10K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | PDDL | 25K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office | PDDL | 25K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | PDDL | 50K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office | PDDL | 50K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | PDDL | 100K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office | PDDL | 100K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | Empty + action | 10K | pickup | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | Empty + action | 10K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | Empty + action | 25K | pickup | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | Empty + action | 25K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | Empty + action | 50K | pickup | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | Empty + action | 50K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | Empty + action | 100K | pickup | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | Empty + action | 100K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | Ours | 10K | pickup | {at(X,Location), at(agent,Location), with(X)} | 7/10 | 2 |
| Office, random items | Ours | 10K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | Ours | 25K | pickup | {at(X,Location), at(agent,Location), with(X)} | 7/10 | 2 |
| Office, random items | Ours | 25K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | Ours | 50K | pickup | {at(X,Location), at(agent,Location), with(X)} | 7/10 | 2 |
| Office, random items | Ours | 50K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | Ours | 100K | pickup | {at(X,Location), at(agent,Location), with(X)} | 7/10 | 2 |
| Office, random items | Ours | 100K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | PDDL | 10K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office, random items | PDDL | 10K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | PDDL | 25K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office, random items | PDDL | 25K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | PDDL | 50K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office, random items | PDDL | 50K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | PDDL | 100K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office, random items | PDDL | 100K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Box World | Empty + action | 10K | pick_key | {at(K,Location), at(agent,Location), neighbor(Dir,K)} | 8/10 | 2 |
| Box World | Empty + action | 10K | unlock | {at(L,Location), at(agent,Location), direction(L,Dir), neighbor(Dir,Key), neighbor(Dir,L)} | 6/10 | 2 |
| Box World | Empty + action | 25K | pick_key | {at(K,Location), at(agent,Location), neighbor(Dir,K)} | 9/10 | 2 |
| Box World | Empty + action | 25K | unlock | {at(L,Location), at(agent,Location), direction(L,Dir), neighbor(Dir,Key), neighbor(Dir,L)} | 8/10 | 2 |
| Box World | Empty + action | 50K | pick_key | {at(K,Location), at(agent,Location), neighbor(Dir,K)} | 9/10 | 2 |
| Box World | Empty + action | 50K | unlock | {at(L,Location), at(agent,Location), direction(L,Dir), neighbor(Dir,L)} | 6/10 | 3 |
| Box World | Empty + action | 100K | pick_key | {at(K,Location), at(agent,Location), neighbor(Dir,K)} | 10/10 | 1 |
| Box World | Empty + action | 100K | unlock | {at(L,Location), at(agent,Location), direction(L,Dir), neighbor(Dir,L)} | 8/10 | 2 |
| Box World | Ours | 10K | pick_key | {at(K,Location), at(agent,Location), neighbor(Dir,K)} | 5/10 | 2 |
| Box World | Ours | 10K | unlock | {at(L,Location), at(agent,Location), direction(L,Dir), neighbor(Dir,L)} | 6/10 | 3 |
| Box World | Ours | 25K | pick_key | {at(K,Location), at(agent,Location), direction(K,Dir), neighbor(Dir,K)} | 6/10 | 2 |
| Box World | Ours | 25K | unlock | {at(L,Location), at(agent,Location), direction(L,Dir), neighbor(Dir,L)} | 6/10 | 4 |
| Box World | Ours | 50K | pick_key | {at(K,Location), at(agent,Location), neighbor(Dir,K)} | 6/10 | 2 |
| Box World | Ours | 50K | unlock | {at(L,Location), at(agent,Location), direction(L,Dir), neighbor(Dir,L)} | 6/10 | 2 |
| Box World | Ours | 100K | pick_key | {at(K,Location), at(agent,Location), neighbor(Dir,K)} | 8/10 | 2 |
| Box World | Ours | 100K | unlock | {at(L,Location), at(agent,Location), neighbor(Dir,L)} | 6/10 | 2 |
| Box World | PDDL | 10K | pick_key | {at(K,Location), at(agent,Location), direction(K,Dir), neighbor(Dir,K)} | 7/10 | 2 |
| Box World | PDDL | 10K | unlock | {at(L,Location), at(agent,Location), neighbor(Dir,L)} | 7/10 | 2 |
| Box World | PDDL | 25K | pick_key | {at(K,Location), at(agent,Location), neighbor(Dir,K)} | 6/10 | 2 |
| Box World | PDDL | 25K | unlock | {at(L,Location), at(agent,Location), direction(L,Dir), neighbor(Dir,L)} | 7/10 | 2 |
| Box World | PDDL | 50K | pick_key | {at(K,Location), at(agent,Location), neighbor(Dir,K)} | 6/10 | 2 |
| Box World | PDDL | 50K | unlock | {at(L,Location), at(agent,Location), neighbor(Dir,L)} | 7/10 | 2 |
| Box World | PDDL | 100K | pick_key | {at(K,Location), at(agent,Location), neighbor(Dir,K)} | 8/10 | 2 |
| Box World | PDDL | 100K | unlock | {at(L,Location), at(agent,Location), neighbor(Dir,L)} | 8/10 | 2 |

### Agreement across N: final φ at N equal to the one at 100K, same seed and start (full_state on)

| setting | start | operator | 10K | 25K | 50K |
|---|---|---|---|---|---|
| Taxi 2p | Empty + action | pickup | 4/10 | 10/10 | 10/10 |
| Taxi 2p | Empty + action | drop | 7/10 | 10/10 | 10/10 |
| Taxi 2p | Ours | pickup | 4/10 | 10/10 | 10/10 |
| Taxi 2p | Ours | drop | 7/10 | 10/10 | 10/10 |
| Taxi 2p | PDDL | pickup | 8/10 | 8/10 | 7/10 |
| Taxi 2p | PDDL | drop | 10/10 | 10/10 | 10/10 |
| Taxi 3p | Empty + action | pickup | 2/10 | 7/10 | 10/10 |
| Taxi 3p | Empty + action | drop | 4/10 | 10/10 | 10/10 |
| Taxi 3p | Ours | pickup | 2/10 | 8/10 | 10/10 |
| Taxi 3p | Ours | drop | 6/10 | 10/10 | 10/10 |
| Taxi 3p | PDDL | pickup | 9/10 | 10/10 | 10/10 |
| Taxi 3p | PDDL | drop | 10/10 | 10/10 | 10/10 |
| Office | Empty + action | pickup | 10/10 | 10/10 | 10/10 |
| Office | Empty + action | deliver | 10/10 | 10/10 | 10/10 |
| Office | Ours | pickup | 10/10 | 10/10 | 10/10 |
| Office | Ours | deliver | 10/10 | 10/10 | 10/10 |
| Office | PDDL | pickup | 10/10 | 10/10 | 10/10 |
| Office | PDDL | deliver | 10/10 | 10/10 | 10/10 |
| Office, random items | Empty + action | pickup | 10/10 | 10/10 | 10/10 |
| Office, random items | Empty + action | deliver | 10/10 | 10/10 | 10/10 |
| Office, random items | Ours | pickup | 10/10 | 10/10 | 10/10 |
| Office, random items | Ours | deliver | 10/10 | 10/10 | 10/10 |
| Office, random items | PDDL | pickup | 10/10 | 10/10 | 10/10 |
| Office, random items | PDDL | deliver | 10/10 | 10/10 | 10/10 |
| Box World | Empty + action | pick_key | 8/10 | 9/10 | 9/10 |
| Box World | Empty + action | unlock | 4/10 | 2/10 | 7/10 |
| Box World | Ours | pick_key | 5/10 | 6/10 | 6/10 |
| Box World | Ours | unlock | 5/10 | 4/10 | 6/10 |
| Box World | PDDL | pick_key | 5/10 | 8/10 | 8/10 |
| Box World | PDDL | unlock | 7/10 | 5/10 | 7/10 |

Seeds whose final φ at N differs from 100K (full_state on): variables only at N, only at 100K, and whether each run reached 0.9.

| setting | start | operator | seed | N | only at N | only at 100K | reached 0.9 at N | reached 0.9 at 100K |
|---|---|---|---|---|---|---|---|---|
| Taxi 2p | Empty + action | pickup | 3000 | 10K | — | at(P,Location) | no | yes |
| Taxi 2p | Empty + action | pickup | 3001 | 10K | — | at(P,Location) | no | yes |
| Taxi 2p | Empty + action | pickup | 3003 | 10K | — | at(P,Location) | no | yes |
| Taxi 2p | Empty + action | pickup | 3004 | 10K | — | at(P,Location) | no | yes |
| Taxi 2p | Empty + action | pickup | 3008 | 10K | — | at(P,Location) | no | yes |
| Taxi 2p | Empty + action | pickup | 3009 | 10K | — | at(P,Location) | no | yes |
| Taxi 2p | Empty + action | drop | 3000 | 10K | — | dest(P,Location) | no | yes |
| Taxi 2p | Empty + action | drop | 3004 | 10K | — | dest(P,Location) | no | yes |
| Taxi 2p | Empty + action | drop | 3009 | 10K | — | at(taxi,Location), dest(P,Location) | no | yes |
| Taxi 2p | Ours | pickup | 3000 | 10K | — | at(P,Location) | no | yes |
| Taxi 2p | Ours | pickup | 3001 | 10K | — | at(P,Location) | no | yes |
| Taxi 2p | Ours | pickup | 3003 | 10K | — | at(P,Location) | no | yes |
| Taxi 2p | Ours | pickup | 3004 | 10K | — | at(P,Location) | no | yes |
| Taxi 2p | Ours | pickup | 3008 | 10K | delivered(P), in(P,taxi) | — | yes | yes |
| Taxi 2p | Ours | pickup | 3009 | 10K | — | at(P,Location) | no | yes |
| Taxi 2p | Ours | drop | 3000 | 10K | — | dest(P,Location) | no | yes |
| Taxi 2p | Ours | drop | 3004 | 10K | — | dest(P,Location) | no | yes |
| Taxi 2p | Ours | drop | 3009 | 10K | — | at(taxi,Location), dest(P,Location) | no | yes |
| Taxi 2p | PDDL | pickup | 3004 | 10K | — | delivered(P), in(P,taxi) | yes | yes |
| Taxi 2p | PDDL | pickup | 3006 | 10K | — | delivered(P), in(P,taxi) | yes | yes |
| Taxi 2p | PDDL | pickup | 3000 | 25K | — | delivered(P), in(P,taxi) | yes | yes |
| Taxi 2p | PDDL | pickup | 3003 | 25K | — | delivered(P), in(P,taxi) | yes | yes |
| Taxi 2p | PDDL | pickup | 3001 | 50K | — | delivered(P), in(P,taxi) | yes | yes |
| Taxi 2p | PDDL | pickup | 3006 | 50K | — | delivered(P), in(P,taxi) | yes | yes |
| Taxi 2p | PDDL | pickup | 3007 | 50K | — | delivered(P), in(P,taxi) | yes | yes |
| Taxi 3p | Empty + action | pickup | 3000 | 10K | — | at(P,Location) | no | yes |
| Taxi 3p | Empty + action | pickup | 3001 | 10K | — | at(P,Location) | no | yes |
| Taxi 3p | Empty + action | pickup | 3002 | 10K | — | at(P,Location) | no | yes |
| Taxi 3p | Empty + action | pickup | 3003 | 10K | — | at(P,Location) | no | yes |
| Taxi 3p | Empty + action | pickup | 3004 | 10K | — | at(P,Location) | no | yes |
| Taxi 3p | Empty + action | pickup | 3005 | 10K | — | at(P,Location) | no | yes |
| Taxi 3p | Empty + action | pickup | 3006 | 10K | — | at(P,Location) | no | yes |
| Taxi 3p | Empty + action | pickup | 3007 | 10K | — | at(P,Location) | no | yes |
| Taxi 3p | Empty + action | pickup | 3000 | 25K | — | at(P,Location) | no | yes |
| Taxi 3p | Empty + action | pickup | 3004 | 25K | — | at(P,Location) | no | yes |
| Taxi 3p | Empty + action | pickup | 3008 | 25K | — | at(P,Location) | no | yes |
| Taxi 3p | Empty + action | drop | 3002 | 10K | — | dest(P,Location) | no | yes |
| Taxi 3p | Empty + action | drop | 3003 | 10K | — | at(taxi,Location), dest(P,Location) | no | yes |
| Taxi 3p | Empty + action | drop | 3004 | 10K | — | dest(P,Location) | no | yes |
| Taxi 3p | Empty + action | drop | 3005 | 10K | — | dest(P,Location) | no | yes |
| Taxi 3p | Empty + action | drop | 3006 | 10K | — | dest(P,Location) | no | yes |
| Taxi 3p | Empty + action | drop | 3007 | 10K | — | dest(P,Location) | no | yes |
| Taxi 3p | Ours | pickup | 3000 | 10K | — | at(P,Location) | no | yes |
| Taxi 3p | Ours | pickup | 3001 | 10K | — | at(P,Location) | no | yes |
| Taxi 3p | Ours | pickup | 3002 | 10K | delivered(P), in(P,taxi) | — | yes | yes |
| Taxi 3p | Ours | pickup | 3003 | 10K | — | at(P,Location) | no | yes |
| Taxi 3p | Ours | pickup | 3004 | 10K | — | at(P,Location) | no | yes |
| Taxi 3p | Ours | pickup | 3005 | 10K | delivered(P), in(P,taxi) | — | yes | yes |
| Taxi 3p | Ours | pickup | 3006 | 10K | — | at(P,Location) | no | yes |
| Taxi 3p | Ours | pickup | 3007 | 10K | — | at(P,Location) | no | yes |
| Taxi 3p | Ours | pickup | 3000 | 25K | — | at(P,Location) | no | yes |
| Taxi 3p | Ours | pickup | 3004 | 25K | — | at(P,Location) | no | yes |
| Taxi 3p | Ours | drop | 3003 | 10K | — | at(taxi,Location), dest(P,Location) | no | yes |
| Taxi 3p | Ours | drop | 3004 | 10K | — | dest(P,Location) | no | yes |
| Taxi 3p | Ours | drop | 3006 | 10K | — | dest(P,Location) | no | yes |
| Taxi 3p | Ours | drop | 3007 | 10K | — | dest(P,Location) | no | yes |
| Taxi 3p | PDDL | pickup | 3000 | 10K | — | delivered(P), in(P,taxi) | yes | yes |
| Box World | Empty + action | pick_key | 3002 | 10K | direction(K,Dir) | — | yes | yes |
| Box World | Empty + action | pick_key | 3007 | 10K | direction(K,Dir) | — | no | yes |
| Box World | Empty + action | pick_key | 3006 | 25K | direction(K,Dir) | — | no | yes |
| Box World | Empty + action | pick_key | 3006 | 50K | direction(K,Dir) | — | yes | yes |
| Box World | Empty + action | unlock | 3001 | 10K | neighbor(Dir,Key) | — | yes | yes |
| Box World | Empty + action | unlock | 3004 | 10K | neighbor(Dir,Key) | — | no | yes |
| Box World | Empty + action | unlock | 3006 | 10K | direction(L,Dir), neighbor(Dir,Key) | — | no | yes |
| Box World | Empty + action | unlock | 3007 | 10K | direction(L,Dir), neighbor(Dir,Key) | — | no | yes |
| Box World | Empty + action | unlock | 3008 | 10K | neighbor(Dir,Key) | — | yes | yes |
| Box World | Empty + action | unlock | 3009 | 10K | neighbor(Dir,Key) | — | no | yes |
| Box World | Empty + action | unlock | 3000 | 25K | neighbor(Dir,Key) | — | yes | yes |
| Box World | Empty + action | unlock | 3001 | 25K | neighbor(Dir,Key) | — | yes | yes |
| Box World | Empty + action | unlock | 3002 | 25K | neighbor(Dir,Key) | — | no | yes |
| Box World | Empty + action | unlock | 3003 | 25K | neighbor(Dir,Key) | — | yes | yes |
| Box World | Empty + action | unlock | 3005 | 25K | neighbor(Dir,Key) | — | no | yes |
| Box World | Empty + action | unlock | 3006 | 25K | direction(L,Dir), neighbor(Dir,Key) | — | no | yes |
| Box World | Empty + action | unlock | 3007 | 25K | direction(L,Dir), neighbor(Dir,Key) | — | no | yes |
| Box World | Empty + action | unlock | 3008 | 25K | neighbor(Dir,Key) | — | yes | yes |
| Box World | Empty + action | unlock | 3001 | 50K | neighbor(Dir,Key) | — | yes | yes |
| Box World | Empty + action | unlock | 3005 | 50K | neighbor(Dir,Key) | — | yes | yes |
| Box World | Empty + action | unlock | 3007 | 50K | direction(L,Dir), neighbor(Dir,Key) | — | yes | yes |
| Box World | Ours | pick_key | 3001 | 10K | — | direction(K,Dir) | yes | yes |
| Box World | Ours | pick_key | 3002 | 10K | direction(K,Dir) | — | yes | yes |
| Box World | Ours | pick_key | 3004 | 10K | direction(K,Dir) | — | no | yes |
| Box World | Ours | pick_key | 3005 | 10K | direction(K,Dir) | — | yes | yes |
| Box World | Ours | pick_key | 3009 | 10K | direction(K,Dir) | — | yes | yes |
| Box World | Ours | pick_key | 3002 | 25K | direction(K,Dir) | — | yes | yes |
| Box World | Ours | pick_key | 3005 | 25K | direction(K,Dir) | — | yes | yes |
| Box World | Ours | pick_key | 3007 | 25K | direction(K,Dir) | — | yes | yes |
| Box World | Ours | pick_key | 3009 | 25K | direction(K,Dir) | — | yes | yes |
| Box World | Ours | pick_key | 3002 | 50K | direction(K,Dir) | — | yes | yes |
| Box World | Ours | pick_key | 3003 | 50K | — | direction(K,Dir) | yes | yes |
| Box World | Ours | pick_key | 3005 | 50K | direction(K,Dir) | — | yes | yes |
| Box World | Ours | pick_key | 3009 | 50K | direction(K,Dir) | — | yes | yes |
| Box World | Ours | unlock | 3003 | 10K | direction(L,Dir) | — | yes | yes |
| Box World | Ours | unlock | 3004 | 10K | neighbor(Dir,Key) | — | no | yes |
| Box World | Ours | unlock | 3006 | 10K | direction(L,Dir) | — | yes | yes |
| Box World | Ours | unlock | 3007 | 10K | direction(L,Dir), neighbor(Dir,Key) | — | no | yes |
| Box World | Ours | unlock | 3008 | 10K | direction(L,Dir) | — | yes | yes |
| Box World | Ours | unlock | 3001 | 25K | neighbor(Dir,Key) | — | yes | yes |
| Box World | Ours | unlock | 3003 | 25K | direction(L,Dir) | — | yes | yes |
| Box World | Ours | unlock | 3004 | 25K | neighbor(Dir,Key) | direction(L,Dir) | no | yes |
| Box World | Ours | unlock | 3006 | 25K | direction(L,Dir) | — | yes | yes |
| Box World | Ours | unlock | 3007 | 25K | direction(L,Dir) | — | yes | yes |
| Box World | Ours | unlock | 3008 | 25K | direction(L,Dir) | — | yes | yes |
| Box World | Ours | unlock | 3002 | 50K | direction(L,Dir) | — | yes | yes |
| Box World | Ours | unlock | 3004 | 50K | — | direction(L,Dir) | yes | yes |
| Box World | Ours | unlock | 3007 | 50K | direction(L,Dir) | — | yes | yes |
| Box World | Ours | unlock | 3008 | 50K | direction(L,Dir) | — | yes | yes |
| Box World | PDDL | pick_key | 3003 | 10K | direction(K,Dir) | — | yes | yes |
| Box World | PDDL | pick_key | 3004 | 10K | direction(K,Dir) | — | yes | yes |
| Box World | PDDL | pick_key | 3005 | 10K | direction(K,Dir) | — | yes | yes |
| Box World | PDDL | pick_key | 3007 | 10K | direction(K,Dir) | — | yes | yes |
| Box World | PDDL | pick_key | 3008 | 10K | direction(K,Dir) | — | yes | yes |
| Box World | PDDL | pick_key | 3004 | 25K | direction(K,Dir) | — | yes | yes |
| Box World | PDDL | pick_key | 3007 | 25K | direction(K,Dir) | — | yes | yes |
| Box World | PDDL | pick_key | 3004 | 50K | direction(K,Dir) | — | yes | yes |
| Box World | PDDL | pick_key | 3007 | 50K | direction(K,Dir) | — | yes | yes |
| Box World | PDDL | unlock | 3001 | 10K | direction(L,Dir) | — | yes | yes |
| Box World | PDDL | unlock | 3004 | 10K | — | direction(L,Dir) | yes | yes |
| Box World | PDDL | unlock | 3007 | 10K | direction(L,Dir) | — | yes | yes |
| Box World | PDDL | unlock | 3000 | 25K | direction(L,Dir) | — | yes | yes |
| Box World | PDDL | unlock | 3002 | 25K | direction(L,Dir) | — | yes | yes |
| Box World | PDDL | unlock | 3006 | 25K | direction(L,Dir) | — | yes | yes |
| Box World | PDDL | unlock | 3007 | 25K | direction(L,Dir) | — | yes | yes |
| Box World | PDDL | unlock | 3009 | 25K | direction(L,Dir) | — | yes | yes |
| Box World | PDDL | unlock | 3000 | 50K | direction(L,Dir) | — | yes | yes |
| Box World | PDDL | unlock | 3002 | 50K | direction(L,Dir) | — | yes | yes |
| Box World | PDDL | unlock | 3003 | 50K | — | direction(L,Dir) | yes | yes |

### Agreement across starts: seeds where the three starts end with the same final φ (full_state on)

| setting | operator | 10K | 25K | 50K | 100K |
|---|---|---|---|---|---|
| Taxi 2p | pickup | 1/10 | 2/10 | 3/10 | 0/10 |
| Taxi 2p | drop | 7/10 | 10/10 | 10/10 | 10/10 |
| Taxi 3p | pickup | 0/10 | 0/10 | 0/10 | 0/10 |
| Taxi 3p | drop | 4/10 | 10/10 | 10/10 | 10/10 |
| Office | pickup | 0/10 | 0/10 | 0/10 | 0/10 |
| Office | deliver | 10/10 | 10/10 | 10/10 | 10/10 |
| Office, random items | pickup | 0/10 | 0/10 | 0/10 | 0/10 |
| Office, random items | deliver | 10/10 | 10/10 | 10/10 | 10/10 |
| Box World | pick_key | 2/10 | 1/10 | 2/10 | 6/10 |
| Box World | unlock | 1/10 | 1/10 | 3/10 | 3/10 |

### Link to success: Taxi, N = 10K, Empty + action and LLM starts (full_state on)

Open ties: ties left open by the chosen candidate at the last iteration (both operators).

| setting | start | reached 0.9 | seeds | key missing | open ties at the last iteration | iterations | stop |
|---|---|---|---|---|---|---|---|
| Taxi 2p | Empty + action | yes | 3002, 3005, 3006, 3007 | 9 [9–9] | 0 [0–0] | 4 [3–4] | no_change 4 |
| Taxi 2p | Empty + action | no | 3000, 3001, 3003, 3004, 3008, 3009 | 14 [13–19] | 2 [0–2] | 2 [2–4] | no_change 6 |
| Taxi 2p | Ours | yes | 3002, 3005, 3006, 3007, 3008 | 3 [3–5] | 0 [0–0] | 4 [2–5] | no_change 5 |
| Taxi 2p | Ours | no | 3000, 3001, 3003, 3004, 3009 | 10 [7–12] | 2 [0–2] | 2 [2–4] | no_change 5 |
| Taxi 3p | Empty + action | yes | 3008, 3009 | 9 [9–9] | 0 [0–0] | 4 [3–4] | no_change 2 |
| Taxi 3p | Empty + action | no | 3000, 3001, 3002, 3003, 3004, 3005, 3006, 3007 | 16 [13–19] | 0 [0–2] | 2 [2–3] | no_change 8 |
| Taxi 3p | Ours | yes | 3002, 3005, 3008, 3009 | 4 [3–5] | 0 [0–0] | 3 [3–3] | no_change 4 |
| Taxi 3p | Ours | no | 3000, 3001, 3003, 3004, 3006, 3007 | 10 [7–12] | 0 [0–2] | 2 [2–3] | no_change 6 |

Per seed:

| setting | start | seed | reached 0.9 | key missing | open ties | iterations | stop |
|---|---|---|---|---|---|---|---|
| Taxi 2p | Empty + action | 3002 | yes | 9 | 0 | 3 | no_change |
| Taxi 2p | Empty + action | 3005 | yes | 9 | 0 | 4 | no_change |
| Taxi 2p | Empty + action | 3006 | yes | 9 | 0 | 4 | no_change |
| Taxi 2p | Empty + action | 3007 | yes | 9 | 0 | 3 | no_change |
| Taxi 2p | Empty + action | 3000 | no | 16 | 2 | 2 | no_change |
| Taxi 2p | Empty + action | 3001 | no | 13 | 2 | 2 | no_change |
| Taxi 2p | Empty + action | 3003 | no | 13 | 2 | 4 | no_change |
| Taxi 2p | Empty + action | 3004 | no | 16 | 0 | 2 | no_change |
| Taxi 2p | Empty + action | 3008 | no | 13 | 2 | 2 | no_change |
| Taxi 2p | Empty + action | 3009 | no | 19 | 0 | 2 | no_change |
| Taxi 2p | Ours | 3002 | yes | 3 | 0 | 4 | no_change |
| Taxi 2p | Ours | 3005 | yes | 4 | 0 | 5 | no_change |
| Taxi 2p | Ours | 3006 | yes | 3 | 0 | 4 | no_change |
| Taxi 2p | Ours | 3007 | yes | 3 | 0 | 3 | no_change |
| Taxi 2p | Ours | 3008 | yes | 5 | 0 | 2 | no_change |
| Taxi 2p | Ours | 3000 | no | 10 | 2 | 2 | no_change |
| Taxi 2p | Ours | 3001 | no | 8 | 2 | 2 | no_change |
| Taxi 2p | Ours | 3003 | no | 7 | 2 | 4 | no_change |
| Taxi 2p | Ours | 3004 | no | 11 | 0 | 2 | no_change |
| Taxi 2p | Ours | 3009 | no | 12 | 0 | 2 | no_change |
| Taxi 3p | Empty + action | 3008 | yes | 9 | 0 | 4 | no_change |
| Taxi 3p | Empty + action | 3009 | yes | 9 | 0 | 3 | no_change |
| Taxi 3p | Empty + action | 3000 | no | 13 | 0 | 3 | no_change |
| Taxi 3p | Empty + action | 3001 | no | 13 | 0 | 3 | no_change |
| Taxi 3p | Empty + action | 3002 | no | 16 | 0 | 2 | no_change |
| Taxi 3p | Empty + action | 3003 | no | 19 | 0 | 2 | no_change |
| Taxi 3p | Empty + action | 3004 | no | 16 | 0 | 3 | no_change |
| Taxi 3p | Empty + action | 3005 | no | 16 | 2 | 2 | no_change |
| Taxi 3p | Empty + action | 3006 | no | 16 | 0 | 2 | no_change |
| Taxi 3p | Empty + action | 3007 | no | 16 | 2 | 2 | no_change |
| Taxi 3p | Ours | 3002 | yes | 5 | 0 | 3 | no_change |
| Taxi 3p | Ours | 3005 | yes | 5 | 0 | 3 | no_change |
| Taxi 3p | Ours | 3008 | yes | 4 | 0 | 3 | no_change |
| Taxi 3p | Ours | 3009 | yes | 3 | 0 | 3 | no_change |
| Taxi 3p | Ours | 3000 | no | 7 | 0 | 3 | no_change |
| Taxi 3p | Ours | 3001 | no | 8 | 0 | 3 | no_change |
| Taxi 3p | Ours | 3003 | no | 12 | 0 | 2 | no_change |
| Taxi 3p | Ours | 3004 | no | 11 | 0 | 3 | no_change |
| Taxi 3p | Ours | 3006 | no | 10 | 0 | 2 | no_change |
| Taxi 3p | Ours | 3007 | no | 11 | 2 | 2 | no_change |

## full_state off

### Refinement effort, final DBN and correctness (full_state off)

| setting | start | N | iterations | added | removed | changed by switch | stop | in-scope edges | key missing | key not needed | D-FOCI recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Taxi 2p | Empty + action | 10K | 3 [2–4] | 16 [13–16] | 0 [0–0] | 0 [0–0] | no_change 10 | 16 [13–16] | 8 [8–11] | 2 [0–2] | 0.20 [0.15–0.20] |
| Taxi 2p | Empty + action | 25K | 2 [2–3] | 16 [13–16] | 0 [0–0] | 0 [0–0] | no_change 10 | 16 [13–16] | 8 [8–9] | 2 [0–2] | 0.20 [0.20–0.20] |
| Taxi 2p | Empty + action | 50K | 2 [2–2] | 16 [13–16] | 0 [0–0] | 0 [0–0] | no_change 10 | 16 [13–16] | 8 [8–9] | 2 [0–2] | 0.20 [0.20–0.20] |
| Taxi 2p | Empty + action | 100K | 2 [2–2] | 16 [13–16] | 0 [0–0] | 0 [0–0] | no_change 10 | 16 [13–16] | 8 [8–9] | 2 [0–2] | 0.20 [0.20–0.20] |
| Taxi 2p | Ours | 10K | 3 [2–4] | 19 [16–19] | 0 [0–3] | 0 [0–4] | no_change 10 | 16 [13–16] | 3 [3–5] | 7 [4–7] | 0.70 [0.70–0.70] |
| Taxi 2p | Ours | 25K | 2 [2–3] | 19 [16–19] | 0 [0–0] | 0 [0–1] | no_change 10 | 16 [13–16] | 3 [3–3] | 6 [4–7] | 0.70 [0.70–0.70] |
| Taxi 2p | Ours | 50K | 2 [2–2] | 19 [16–19] | 0 [0–0] | 0 [0–1] | no_change 10 | 16 [13–16] | 3 [3–3] | 6 [5–7] | 0.70 [0.70–0.70] |
| Taxi 2p | Ours | 100K | 2 [2–3] | 19 [16–19] | 0 [0–2] | 0 [0–3] | no_change 10 | 16 [13–16] | 3 [3–3] | 7 [3–7] | 0.70 [0.70–0.70] |
| Taxi 2p | PDDL | 10K | 2 [2–3] | 4 [1–4] | 15 [15–22] | 0 [0–0] | no_change 10 | 22 [13–22] | 0 [0–1] | 9 [5–9] | 0.80 [0.70–0.80] |
| Taxi 2p | PDDL | 25K | 2 [2–2] | 4 [4–4] | 15 [15–15] | 0 [0–0] | no_change 10 | 22 [22–22] | 0 [0–0] | 9 [9–9] | 0.80 [0.80–0.80] |
| Taxi 2p | PDDL | 50K | 2 [2–2] | 4 [1–4] | 15 [15–15] | 0 [0–0] | no_change 10 | 22 [19–22] | 0 [0–1] | 9 [7–9] | 0.80 [0.80–0.80] |
| Taxi 2p | PDDL | 100K | 2 [2–3] | 1 [1–4] | 15 [15–15] | 0 [0–0] | no_change 10 | 19 [19–22] | 1 [0–1] | 7 [7–9] | 0.80 [0.80–0.80] |
| Taxi 3p | Empty + action | 10K | 3 [2–4] | 16 [13–16] | 0 [0–0] | 0 [0–0] | no_change 10 | 16 [13–16] | 8 [8–9] | 2 [0–2] | 0.20 [0.20–0.20] |
| Taxi 3p | Empty + action | 25K | 2 [2–3] | 16 [16–16] | 0 [0–0] | 0 [0–0] | no_change 10 | 16 [16–16] | 8 [8–8] | 2 [2–2] | 0.20 [0.20–0.20] |
| Taxi 3p | Empty + action | 50K | 2 [2–2] | 16 [16–16] | 0 [0–0] | 0 [0–0] | no_change 10 | 16 [16–16] | 8 [8–8] | 2 [2–2] | 0.20 [0.20–0.20] |
| Taxi 3p | Empty + action | 100K | 2 [2–2] | 16 [16–16] | 0 [0–0] | 0 [0–0] | no_change 10 | 16 [16–16] | 8 [8–8] | 2 [2–2] | 0.20 [0.20–0.20] |
| Taxi 3p | Ours | 10K | 3 [2–4] | 19 [16–20] | 0 [0–6] | 0 [0–8] | no_change 10 | 16 [13–16] | 3 [3–4] | 6 [5–8] | 0.70 [0.65–0.75] |
| Taxi 3p | Ours | 25K | 2 [2–3] | 19 [19–19] | 0 [0–3] | 0 [0–4] | no_change 10 | 16 [16–16] | 3 [3–3] | 7 [5–7] | 0.70 [0.70–0.70] |
| Taxi 3p | Ours | 50K | 2 [2–2] | 19 [19–19] | 0 [0–0] | 0 [0–1] | no_change 10 | 16 [16–16] | 3 [3–3] | 7 [6–7] | 0.70 [0.70–0.70] |
| Taxi 3p | Ours | 100K | 2 [2–2] | 19 [19–19] | 0 [0–0] | 0 [0–1] | no_change 10 | 16 [16–16] | 3 [3–3] | 7 [6–7] | 0.70 [0.70–0.70] |
| Taxi 3p | PDDL | 10K | 2 [2–3] | 4 [1–4] | 15 [15–22] | 0 [0–0] | no_change 10 | 22 [16–22] | 0 [0–1] | 9 [7–9] | 0.80 [0.75–0.80] |
| Taxi 3p | PDDL | 25K | 2 [2–2] | 4 [4–4] | 15 [15–15] | 0 [0–0] | no_change 10 | 22 [22–22] | 0 [0–0] | 9 [9–9] | 0.80 [0.80–0.80] |
| Taxi 3p | PDDL | 50K | 2 [2–2] | 4 [4–4] | 15 [15–15] | 0 [0–0] | no_change 10 | 22 [22–22] | 0 [0–0] | 9 [9–9] | 0.80 [0.80–0.80] |
| Taxi 3p | PDDL | 100K | 2 [2–3] | 4 [1–4] | 15 [15–15] | 0 [0–0] | no_change 10 | 22 [19–22] | 0 [0–1] | 9 [7–9] | 0.80 [0.80–0.80] |
| Office | Empty + action | 10K | 2 [2–2] | 9 [9–9] | 0 [0–0] | 0 [0–0] | no_change 10 | 9 [9–9] | 14 [14–14] | 0 [0–0] | 0.12 [0.12–0.12] |
| Office | Empty + action | 25K | 2 [2–2] | 9 [9–9] | 0 [0–0] | 0 [0–0] | no_change 10 | 9 [9–9] | 14 [14–14] | 0 [0–0] | 0.12 [0.12–0.12] |
| Office | Empty + action | 50K | 2 [2–2] | 9 [9–9] | 0 [0–0] | 0 [0–0] | no_change 10 | 9 [9–9] | 14 [14–14] | 0 [0–0] | 0.12 [0.12–0.12] |
| Office | Empty + action | 100K | 2 [2–2] | 9 [9–9] | 0 [0–0] | 0 [0–0] | no_change 10 | 9 [9–9] | 14 [14–14] | 0 [0–0] | 0.12 [0.12–0.12] |
| Office | Ours | 10K | 2 [2–2] | 7 [6–8] | 19 [17–21] | 11 [8–27] | no_change 10 | 10 [9–10] | 8 [7–8] | 4 [4–6] | 0.71 [0.71–0.76] |
| Office | Ours | 25K | 2 [2–2] | 7 [6–8] | 19 [17–21] | 11 [8–27] | no_change 10 | 10 [9–10] | 8 [7–8] | 4 [4–6] | 0.71 [0.71–0.76] |
| Office | Ours | 50K | 2 [2–2] | 7 [6–8] | 19 [17–21] | 11 [8–27] | no_change 10 | 10 [9–10] | 8 [7–8] | 4 [4–6] | 0.71 [0.71–0.76] |
| Office | Ours | 100K | 2 [2–2] | 7 [6–8] | 19 [17–21] | 11 [8–27] | no_change 10 | 10 [9–10] | 8 [7–8] | 4 [4–6] | 0.71 [0.71–0.76] |
| Office | PDDL | 10K | 2 [2–2] | 1 [1–1] | 15 [15–15] | 0 [0–0] | no_change 10 | 12 [12–12] | 10 [10–10] | 8 [8–8] | 0.71 [0.71–0.71] |
| Office | PDDL | 25K | 2 [2–2] | 1 [1–1] | 15 [15–15] | 0 [0–0] | no_change 10 | 12 [12–12] | 10 [10–10] | 8 [8–8] | 0.71 [0.71–0.71] |
| Office | PDDL | 50K | 2 [2–2] | 1 [1–1] | 15 [15–15] | 0 [0–0] | no_change 10 | 12 [12–12] | 10 [10–10] | 8 [8–8] | 0.71 [0.71–0.71] |
| Office | PDDL | 100K | 2 [2–2] | 1 [1–1] | 15 [15–15] | 0 [0–0] | no_change 10 | 12 [12–12] | 10 [10–10] | 8 [8–8] | 0.71 [0.71–0.71] |
| Office, random items | Empty + action | 10K | 2 [2–3] | 3 [3–6] | 0 [0–0] | 0 [0–0] | no_change 10 | 3 [3–6] | 20 [17–20] | 0 [0–0] | 0.00 [0.00–0.06] |
| Office, random items | Empty + action | 25K | 2 [2–4] | 6 [3–9] | 0 [0–0] | 0 [0–0] | no_change 10 | 6 [3–9] | 17 [14–20] | 0 [0–0] | 0.06 [0.00–0.12] |
| Office, random items | Empty + action | 50K | 2 [2–4] | 9 [6–9] | 0 [0–0] | 0 [0–0] | no_change 10 | 9 [6–9] | 14 [14–17] | 0 [0–0] | 0.12 [0.06–0.12] |
| Office, random items | Empty + action | 100K | 2 [2–3] | 9 [6–9] | 0 [0–0] | 0 [0–0] | no_change 10 | 9 [6–9] | 14 [14–17] | 0 [0–0] | 0.12 [0.06–0.12] |
| Office, random items | Ours | 10K | 2 [2–4] | 5 [3–7] | 14 [0–21] | 14 [4–18] | no_change 10 | 10 [3–14] | 9 [8–11] | 4 [1–8] | 0.74 [0.59–0.76] |
| Office, random items | Ours | 25K | 3 [2–4] | 6 [3–9] | 19 [0–22] | 16 [4–20] | no_change 10 | 9 [3–14] | 9 [8–9] | 4 [1–8] | 0.68 [0.59–0.76] |
| Office, random items | Ours | 50K | 2 [2–3] | 6 [4–9] | 18 [5–22] | 11 [8–23] | no_change 10 | 10 [9–12] | 9 [7–9] | 4 [3–4] | 0.71 [0.59–0.71] |
| Office, random items | Ours | 100K | 2 [2–3] | 7 [6–9] | 19 [17–21] | 11 [0–27] | no_change 10 | 10 [9–10] | 8 [7–9] | 4 [3–6] | 0.71 [0.59–0.76] |
| Office, random items | PDDL | 10K | 2 [2–2] | 1 [1–1] | 15 [15–15] | 0 [0–0] | no_change 10 | 12 [12–12] | 10 [10–10] | 8 [8–8] | 0.71 [0.71–0.71] |
| Office, random items | PDDL | 25K | 2 [2–2] | 1 [1–1] | 15 [15–15] | 0 [0–0] | no_change 10 | 12 [12–12] | 10 [10–10] | 8 [8–8] | 0.71 [0.71–0.71] |
| Office, random items | PDDL | 50K | 2 [2–2] | 1 [1–1] | 15 [15–15] | 0 [0–0] | no_change 10 | 12 [12–12] | 10 [10–10] | 8 [8–8] | 0.71 [0.71–0.71] |
| Office, random items | PDDL | 100K | 2 [2–2] | 1 [1–1] | 15 [15–15] | 0 [0–0] | no_change 10 | 12 [12–12] | 10 [10–10] | 8 [8–8] | 0.71 [0.71–0.71] |
| Box World | Empty + action | 10K | 6 [3–8] | 27 [0–33] | 0 [0–0] | 0 [0–0] | no_change 10 | 27 [0–33] | — | — | 0.00 [0.00–0.00] |
| Box World | Empty + action | 25K | 5 [4–8] | 34 [32–38] | 0 [0–0] | 0 [0–0] | no_change 10 | 34 [32–38] | — | — | 0.00 [0.00–0.00] |
| Box World | Empty + action | 50K | 4 [4–7] | 36 [33–42] | 0 [0–0] | 0 [0–0] | no_change 10 | 36 [33–42] | — | — | 0.00 [0.00–0.00] |
| Box World | Empty + action | 100K | 4 [4–5] | 35 [31–36] | 0 [0–0] | 0 [0–0] | no_change 10 | 35 [31–36] | — | — | 0.00 [0.00–0.00] |
| Box World | Ours | 10K | 7 [4–10] | 36 [32–49] | 18 [12–21] | 12 [4–22] | no_change 8, iteration_limit 2 | 36 [30–47] | — | — | 0.28 [0.28–0.39] |
| Box World | Ours | 25K | 6 [5–8] | 42 [35–59] | 16 [12–21] | 11 [8–25] | no_change 10 | 40 [35–49] | — | — | 0.28 [0.22–0.39] |
| Box World | Ours | 50K | 5 [4–5] | 45 [37–51] | 16 [12–20] | 9 [8–16] | no_change 10 | 44 [37–51] | — | — | 0.28 [0.22–0.39] |
| Box World | Ours | 100K | 4 [4–5] | 40 [35–46] | 16 [12–20] | 9 [0–16] | no_change 10 | 39 [34–46] | — | — | 0.28 [0.22–0.33] |
| Box World | PDDL | 10K | 7 [5–10] | 32 [24–39] | 34 [12–36] | 0 [0–0] | no_change 9, iteration_limit 1 | 32 [25–58] | — | — | 0.22 [0.17–0.22] |
| Box World | PDDL | 25K | 6 [4–8] | 31 [27–40] | 34 [34–34] | 0 [0–0] | no_change 10 | 32 [28–41] | — | — | 0.17 [0.17–0.22] |
| Box World | PDDL | 50K | 4 [4–6] | 36 [31–42] | 34 [34–34] | 0 [0–0] | no_change 10 | 37 [32–43] | — | — | 0.17 [0.17–0.22] |
| Box World | PDDL | 100K | 4 [4–5] | 34 [31–40] | 34 [34–34] | 0 [0–0] | no_change 10 | 35 [32–41] | — | — | 0.17 [0.17–0.17] |

### Final φ per operator, most common over the 10 seeds (full_state off)

| setting | start | N | operator | most common final φ | seeds | distinct φ |
|---|---|---|---|---|---|---|
| Taxi 2p | Empty + action | 10K | pickup | {at(P,Location), at(taxi,Location), dest(P,Location)} | 9/10 | 2 |
| Taxi 2p | Empty + action | 10K | drop | {at(taxi,Location), dest(P,Location)} | 9/10 | 2 |
| Taxi 2p | Empty + action | 25K | pickup | {at(P,Location), at(taxi,Location), dest(P,Location)} | 8/10 | 2 |
| Taxi 2p | Empty + action | 25K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | Empty + action | 50K | pickup | {at(P,Location), at(taxi,Location), dest(P,Location)} | 9/10 | 2 |
| Taxi 2p | Empty + action | 50K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | Empty + action | 100K | pickup | {at(P,Location), at(taxi,Location), dest(P,Location)} | 9/10 | 2 |
| Taxi 2p | Empty + action | 100K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | Ours | 10K | pickup | {at(P,Location), at(taxi,Location), dest(P,Location)} | 9/10 | 2 |
| Taxi 2p | Ours | 10K | drop | {at(taxi,Location), dest(P,Location)} | 9/10 | 2 |
| Taxi 2p | Ours | 25K | pickup | {at(P,Location), at(taxi,Location), dest(P,Location)} | 8/10 | 2 |
| Taxi 2p | Ours | 25K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | Ours | 50K | pickup | {at(P,Location), at(taxi,Location), dest(P,Location)} | 9/10 | 2 |
| Taxi 2p | Ours | 50K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | Ours | 100K | pickup | {at(P,Location), at(taxi,Location), dest(P,Location)} | 9/10 | 2 |
| Taxi 2p | Ours | 100K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | PDDL | 10K | pickup | {at(P,Location), at(taxi,Location), delivered(P), dest(P,Location), in(P,taxi)} | 6/10 | 3 |
| Taxi 2p | PDDL | 10K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | PDDL | 25K | pickup | {at(P,Location), at(taxi,Location), delivered(P), dest(P,Location), in(P,taxi)} | 10/10 | 1 |
| Taxi 2p | PDDL | 25K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | PDDL | 50K | pickup | {at(P,Location), at(taxi,Location), delivered(P), dest(P,Location), in(P,taxi)} | 9/10 | 2 |
| Taxi 2p | PDDL | 50K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 2p | PDDL | 100K | pickup | {at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)} | 6/10 | 2 |
| Taxi 2p | PDDL | 100K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Empty + action | 10K | pickup | {at(P,Location), at(taxi,Location), dest(P,Location)} | 9/10 | 2 |
| Taxi 3p | Empty + action | 10K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Empty + action | 25K | pickup | {at(P,Location), at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Empty + action | 25K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Empty + action | 50K | pickup | {at(P,Location), at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Empty + action | 50K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Empty + action | 100K | pickup | {at(P,Location), at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Empty + action | 100K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Ours | 10K | pickup | {at(P,Location), at(taxi,Location), dest(P,Location)} | 9/10 | 2 |
| Taxi 3p | Ours | 10K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Ours | 25K | pickup | {at(P,Location), at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Ours | 25K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Ours | 50K | pickup | {at(P,Location), at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Ours | 50K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Ours | 100K | pickup | {at(P,Location), at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | Ours | 100K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | PDDL | 10K | pickup | {at(P,Location), at(taxi,Location), delivered(P), dest(P,Location), in(P,taxi)} | 6/10 | 3 |
| Taxi 3p | PDDL | 10K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | PDDL | 25K | pickup | {at(P,Location), at(taxi,Location), delivered(P), dest(P,Location), in(P,taxi)} | 10/10 | 1 |
| Taxi 3p | PDDL | 25K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | PDDL | 50K | pickup | {at(P,Location), at(taxi,Location), delivered(P), dest(P,Location), in(P,taxi)} | 10/10 | 1 |
| Taxi 3p | PDDL | 50K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Taxi 3p | PDDL | 100K | pickup | {at(P,Location), at(taxi,Location), delivered(P), dest(P,Location), in(P,taxi)} | 7/10 | 2 |
| Taxi 3p | PDDL | 100K | drop | {at(taxi,Location), dest(P,Location)} | 10/10 | 1 |
| Office | Empty + action | 10K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office | Empty + action | 10K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | Empty + action | 25K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office | Empty + action | 25K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | Empty + action | 50K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office | Empty + action | 50K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | Empty + action | 100K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office | Empty + action | 100K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | Ours | 10K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office | Ours | 10K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | Ours | 25K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office | Ours | 25K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | Ours | 50K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office | Ours | 50K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | Ours | 100K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office | Ours | 100K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | PDDL | 10K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office | PDDL | 10K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | PDDL | 25K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office | PDDL | 25K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | PDDL | 50K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office | PDDL | 50K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office | PDDL | 100K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office | PDDL | 100K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | Empty + action | 10K | pickup | {at(X,Location)} | 7/10 | 2 |
| Office, random items | Empty + action | 10K | deliver | {} | 10/10 | 1 |
| Office, random items | Empty + action | 25K | pickup | {at(X,Location), at(agent,Location)} | 9/10 | 2 |
| Office, random items | Empty + action | 25K | deliver | {} | 7/10 | 2 |
| Office, random items | Empty + action | 50K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office, random items | Empty + action | 50K | deliver | {at(agent,Location)} | 7/10 | 2 |
| Office, random items | Empty + action | 100K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office, random items | Empty + action | 100K | deliver | {at(agent,Location)} | 9/10 | 2 |
| Office, random items | Ours | 10K | pickup | {at(X,Location), at(agent,Location)} | 8/10 | 2 |
| Office, random items | Ours | 10K | deliver | {} | 3/10 | 4 |
| Office, random items | Ours | 25K | pickup | {at(X,Location), at(agent,Location)} | 9/10 | 2 |
| Office, random items | Ours | 25K | deliver | {at(agent,Location)} | 6/10 | 4 |
| Office, random items | Ours | 50K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office, random items | Ours | 50K | deliver | {at(agent,Location)} | 8/10 | 2 |
| Office, random items | Ours | 100K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office, random items | Ours | 100K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | PDDL | 10K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office, random items | PDDL | 10K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | PDDL | 25K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office, random items | PDDL | 25K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | PDDL | 50K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office, random items | PDDL | 50K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Office, random items | PDDL | 100K | pickup | {at(X,Location), at(agent,Location)} | 10/10 | 1 |
| Office, random items | PDDL | 100K | deliver | {at(agent,Location)} | 10/10 | 1 |
| Box World | Empty + action | 10K | pick_key | {at(K,Location), at(Lock,Location), at(agent,Location), direction(Lock,Dir), neighbor(Dir,K), neighbor(Dir,Lock)} | 7/10 | 3 |
| Box World | Empty + action | 10K | unlock | {at(Key,Location), at(L,Location), at(agent,Location), direction(L,Dir), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed)} | 4/10 | 6 |
| Box World | Empty + action | 25K | pick_key | {at(K,Location), at(Lock,Location), at(agent,Location), direction(Lock,Dir), neighbor(Dir,K), neighbor(Dir,Lock), neighbor(Dir,Sensed)} | 9/10 | 2 |
| Box World | Empty + action | 25K | unlock | {at(Key,Location), at(L,Location), at(agent,Location), direction(Key,Dir), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed)} | 4/10 | 6 |
| Box World | Empty + action | 50K | pick_key | {at(K,Location), at(Lock,Location), at(agent,Location), direction(Lock,Dir), neighbor(Dir,K), neighbor(Dir,Lock), neighbor(Dir,Sensed)} | 9/10 | 2 |
| Box World | Empty + action | 50K | unlock | {at(Key,Location), at(L,Location), at(agent,Location), direction(Key,Dir), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed)} | 6/10 | 4 |
| Box World | Empty + action | 100K | pick_key | {at(K,Location), at(Lock,Location), at(agent,Location), direction(Lock,Dir), neighbor(Dir,K), neighbor(Dir,Lock), neighbor(Dir,Sensed)} | 10/10 | 1 |
| Box World | Empty + action | 100K | unlock | {at(Key,Location), at(L,Location), at(agent,Location), direction(Key,Dir), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed)} | 6/10 | 2 |
| Box World | Ours | 10K | pick_key | {at(K,Location), at(Lock,Location), at(agent,Location), direction(K,Dir), direction(Lock,Dir), neighbor(Dir,K), neighbor(Dir,Lock)} | 5/10 | 4 |
| Box World | Ours | 10K | unlock | {at(Key,Location), at(L,Location), at(agent,Location), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed)} | 5/10 | 4 |
| Box World | Ours | 25K | pick_key | {at(K,Location), at(Lock,Location), at(agent,Location), direction(Lock,Dir), neighbor(Dir,K), neighbor(Dir,Lock), neighbor(Dir,Sensed)} | 8/10 | 3 |
| Box World | Ours | 25K | unlock | {at(Key,Location), at(L,Location), at(agent,Location), direction(Key,Dir), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed)} | 3/10 | 5 |
| Box World | Ours | 50K | pick_key | {at(K,Location), at(Lock,Location), at(agent,Location), direction(Lock,Dir), neighbor(Dir,K), neighbor(Dir,Lock), neighbor(Dir,Sensed)} | 6/10 | 2 |
| Box World | Ours | 50K | unlock | {at(Key,Location), at(L,Location), at(agent,Location), direction(Key,Dir), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed)} | 4/10 | 4 |
| Box World | Ours | 100K | pick_key | {at(K,Location), at(Lock,Location), at(agent,Location), direction(Lock,Dir), neighbor(Dir,K), neighbor(Dir,Lock), neighbor(Dir,Sensed)} | 9/10 | 2 |
| Box World | Ours | 100K | unlock | {at(Key,Location), at(L,Location), at(agent,Location), direction(Key,Dir), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed)} | 4/10 | 5 |
| Box World | PDDL | 10K | pick_key | {at(K,Location), at(Lock,Location), at(agent,Location), direction(K,Dir), direction(Lock,Dir), neighbor(Dir,K), neighbor(Dir,Lock)} | 6/10 | 3 |
| Box World | PDDL | 10K | unlock | {at(Key,Location), at(agent,Location), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed)} | 5/10 | 5 |
| Box World | PDDL | 25K | pick_key | {at(K,Location), at(Lock,Location), at(agent,Location), direction(Lock,Dir), neighbor(Dir,K), neighbor(Dir,Lock), neighbor(Dir,Sensed)} | 6/10 | 3 |
| Box World | PDDL | 25K | unlock | {at(Key,Location), at(agent,Location), direction(Key,Dir), neighbor(Dir,Key), neighbor(Dir,L)} | 5/10 | 5 |
| Box World | PDDL | 50K | pick_key | {at(K,Location), at(Lock,Location), at(agent,Location), direction(Lock,Dir), neighbor(Dir,K), neighbor(Dir,Lock), neighbor(Dir,Sensed)} | 8/10 | 2 |
| Box World | PDDL | 50K | unlock | {at(Key,Location), at(agent,Location), direction(Key,Dir), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed)} | 6/10 | 3 |
| Box World | PDDL | 100K | pick_key | {at(K,Location), at(Lock,Location), at(agent,Location), direction(Lock,Dir), neighbor(Dir,K), neighbor(Dir,Lock), neighbor(Dir,Sensed)} | 10/10 | 1 |
| Box World | PDDL | 100K | unlock | {at(Key,Location), at(agent,Location), direction(Key,Dir), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed)} | 7/10 | 3 |

### Agreement across N: final φ at N equal to the one at 100K, same seed and start (full_state off)

| setting | start | operator | 10K | 25K | 50K |
|---|---|---|---|---|---|
| Taxi 2p | Empty + action | pickup | 8/10 | 9/10 | 8/10 |
| Taxi 2p | Empty + action | drop | 9/10 | 10/10 | 10/10 |
| Taxi 2p | Ours | pickup | 8/10 | 9/10 | 8/10 |
| Taxi 2p | Ours | drop | 9/10 | 10/10 | 10/10 |
| Taxi 2p | PDDL | pickup | 4/10 | 4/10 | 5/10 |
| Taxi 2p | PDDL | drop | 10/10 | 10/10 | 10/10 |
| Taxi 3p | Empty + action | pickup | 9/10 | 10/10 | 10/10 |
| Taxi 3p | Empty + action | drop | 10/10 | 10/10 | 10/10 |
| Taxi 3p | Ours | pickup | 9/10 | 10/10 | 10/10 |
| Taxi 3p | Ours | drop | 10/10 | 10/10 | 10/10 |
| Taxi 3p | PDDL | pickup | 7/10 | 7/10 | 7/10 |
| Taxi 3p | PDDL | drop | 10/10 | 10/10 | 10/10 |
| Office | Empty + action | pickup | 10/10 | 10/10 | 10/10 |
| Office | Empty + action | deliver | 10/10 | 10/10 | 10/10 |
| Office | Ours | pickup | 10/10 | 10/10 | 10/10 |
| Office | Ours | deliver | 10/10 | 10/10 | 10/10 |
| Office | PDDL | pickup | 10/10 | 10/10 | 10/10 |
| Office | PDDL | deliver | 10/10 | 10/10 | 10/10 |
| Office, random items | Empty + action | pickup | 3/10 | 9/10 | 10/10 |
| Office, random items | Empty + action | deliver | 1/10 | 4/10 | 8/10 |
| Office, random items | Ours | pickup | 8/10 | 9/10 | 10/10 |
| Office, random items | Ours | deliver | 2/10 | 6/10 | 8/10 |
| Office, random items | PDDL | pickup | 10/10 | 10/10 | 10/10 |
| Office, random items | PDDL | deliver | 10/10 | 10/10 | 10/10 |
| Box World | Empty + action | pick_key | 1/10 | 9/10 | 9/10 |
| Box World | Empty + action | unlock | 0/10 | 1/10 | 4/10 |
| Box World | Ours | pick_key | 3/10 | 9/10 | 7/10 |
| Box World | Ours | unlock | 1/10 | 1/10 | 5/10 |
| Box World | PDDL | pick_key | 0/10 | 6/10 | 8/10 |
| Box World | PDDL | unlock | 0/10 | 2/10 | 7/10 |

Seeds whose final φ at N differs from 100K (full_state off): variables only at N, only at 100K, and whether each run reached 0.9.

| setting | start | operator | seed | N | only at N | only at 100K | reached 0.9 at N | reached 0.9 at 100K |
|---|---|---|---|---|---|---|---|---|
| Taxi 2p | Empty + action | pickup | 3003 | 10K | — | dest(P,Location) | yes | yes |
| Taxi 2p | Empty + action | pickup | 3006 | 10K | dest(P,Location) | — | yes | yes |
| Taxi 2p | Empty + action | pickup | 3001 | 25K | — | dest(P,Location) | yes | yes |
| Taxi 2p | Empty + action | pickup | 3002 | 50K | — | dest(P,Location) | yes | yes |
| Taxi 2p | Empty + action | pickup | 3006 | 50K | dest(P,Location) | — | yes | yes |
| Taxi 2p | Empty + action | drop | 3004 | 10K | — | at(taxi,Location) | no | yes |
| Taxi 2p | Ours | pickup | 3003 | 10K | — | dest(P,Location) | yes | yes |
| Taxi 2p | Ours | pickup | 3006 | 10K | dest(P,Location) | — | yes | yes |
| Taxi 2p | Ours | pickup | 3001 | 25K | — | dest(P,Location) | yes | yes |
| Taxi 2p | Ours | pickup | 3002 | 50K | — | dest(P,Location) | yes | yes |
| Taxi 2p | Ours | pickup | 3006 | 50K | dest(P,Location) | — | yes | yes |
| Taxi 2p | Ours | drop | 3004 | 10K | — | at(taxi,Location) | no | yes |
| Taxi 2p | PDDL | pickup | 3003 | 10K | dest(P,Location) | delivered(P), in(P,taxi) | no | yes |
| Taxi 2p | PDDL | pickup | 3005 | 10K | dest(P,Location) | delivered(P), in(P,taxi) | yes | yes |
| Taxi 2p | PDDL | pickup | 3006 | 10K | — | delivered(P), in(P,taxi) | yes | yes |
| Taxi 2p | PDDL | pickup | 3007 | 10K | dest(P,Location) | — | no | yes |
| Taxi 2p | PDDL | pickup | 3008 | 10K | dest(P,Location) | — | no | yes |
| Taxi 2p | PDDL | pickup | 3009 | 10K | dest(P,Location) | delivered(P), in(P,taxi) | yes | yes |
| Taxi 2p | PDDL | pickup | 3003 | 25K | dest(P,Location) | — | yes | yes |
| Taxi 2p | PDDL | pickup | 3005 | 25K | dest(P,Location) | — | yes | yes |
| Taxi 2p | PDDL | pickup | 3006 | 25K | dest(P,Location) | — | yes | yes |
| Taxi 2p | PDDL | pickup | 3007 | 25K | dest(P,Location) | — | yes | yes |
| Taxi 2p | PDDL | pickup | 3008 | 25K | dest(P,Location) | — | yes | yes |
| Taxi 2p | PDDL | pickup | 3009 | 25K | dest(P,Location) | — | yes | yes |
| Taxi 2p | PDDL | pickup | 3003 | 50K | dest(P,Location) | — | yes | yes |
| Taxi 2p | PDDL | pickup | 3005 | 50K | dest(P,Location) | — | yes | yes |
| Taxi 2p | PDDL | pickup | 3006 | 50K | dest(P,Location) | — | yes | yes |
| Taxi 2p | PDDL | pickup | 3007 | 50K | dest(P,Location) | — | yes | yes |
| Taxi 2p | PDDL | pickup | 3008 | 50K | dest(P,Location) | — | yes | yes |
| Taxi 3p | Empty + action | pickup | 3001 | 10K | — | dest(P,Location) | yes | yes |
| Taxi 3p | Ours | pickup | 3001 | 10K | — | dest(P,Location) | yes | yes |
| Taxi 3p | PDDL | pickup | 3000 | 10K | dest(P,Location) | delivered(P), in(P,taxi) | yes | yes |
| Taxi 3p | PDDL | pickup | 3001 | 10K | dest(P,Location) | delivered(P), in(P,taxi) | no | yes |
| Taxi 3p | PDDL | pickup | 3008 | 10K | — | delivered(P), in(P,taxi) | no | yes |
| Taxi 3p | PDDL | pickup | 3000 | 25K | dest(P,Location) | — | yes | yes |
| Taxi 3p | PDDL | pickup | 3001 | 25K | dest(P,Location) | — | yes | yes |
| Taxi 3p | PDDL | pickup | 3004 | 25K | dest(P,Location) | — | yes | yes |
| Taxi 3p | PDDL | pickup | 3000 | 50K | dest(P,Location) | — | yes | yes |
| Taxi 3p | PDDL | pickup | 3001 | 50K | dest(P,Location) | — | yes | yes |
| Taxi 3p | PDDL | pickup | 3004 | 50K | dest(P,Location) | — | yes | yes |
| Office, random items | Empty + action | pickup | 3000 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | pickup | 3002 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | pickup | 3003 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | pickup | 3006 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | pickup | 3007 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | pickup | 3008 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | pickup | 3009 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | pickup | 3000 | 25K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | deliver | 3001 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | deliver | 3002 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | deliver | 3003 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | deliver | 3004 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | deliver | 3005 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | deliver | 3006 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | deliver | 3007 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | deliver | 3008 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | deliver | 3009 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | deliver | 3001 | 25K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | deliver | 3002 | 25K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | deliver | 3003 | 25K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | deliver | 3005 | 25K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | deliver | 3007 | 25K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | deliver | 3009 | 25K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | deliver | 3001 | 50K | — | at(agent,Location) | no | no |
| Office, random items | Empty + action | deliver | 3008 | 50K | — | at(agent,Location) | no | no |
| Office, random items | Ours | pickup | 3001 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Ours | pickup | 3004 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Ours | pickup | 3004 | 25K | — | at(agent,Location) | no | no |
| Office, random items | Ours | deliver | 3001 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Ours | deliver | 3002 | 10K | delivered(X), with(X) | — | no | no |
| Office, random items | Ours | deliver | 3003 | 10K | delivered(X) | — | no | no |
| Office, random items | Ours | deliver | 3004 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Ours | deliver | 3005 | 10K | delivered(X), with(X) | — | no | no |
| Office, random items | Ours | deliver | 3006 | 10K | delivered(X) | — | no | no |
| Office, random items | Ours | deliver | 3007 | 10K | — | at(agent,Location) | no | no |
| Office, random items | Ours | deliver | 3008 | 10K | delivered(X), with(X) | — | no | no |
| Office, random items | Ours | deliver | 3001 | 25K | delivered(X) | — | no | no |
| Office, random items | Ours | deliver | 3004 | 25K | — | at(agent,Location) | no | no |
| Office, random items | Ours | deliver | 3005 | 25K | delivered(X), with(X) | — | no | no |
| Office, random items | Ours | deliver | 3007 | 25K | — | at(agent,Location) | no | no |
| Office, random items | Ours | deliver | 3001 | 50K | delivered(X) | — | no | no |
| Office, random items | Ours | deliver | 3004 | 50K | delivered(X) | — | no | no |
| Box World | Empty + action | pick_key | 3000 | 10K | — | at(K,Location), at(Lock,Location), at(agent,Location), direction(Lock,Dir), neighbor(Dir,K), neighbor(Dir,Lock), neighbor(Dir,Sensed) | no | yes |
| Box World | Empty + action | pick_key | 3001 | 10K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | Empty + action | pick_key | 3002 | 10K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | Empty + action | pick_key | 3003 | 10K | — | at(K,Location), at(Lock,Location), at(agent,Location), direction(Lock,Dir), neighbor(Dir,K), neighbor(Dir,Lock), neighbor(Dir,Sensed) | no | yes |
| Box World | Empty + action | pick_key | 3004 | 10K | — | neighbor(Dir,Sensed) | no | no |
| Box World | Empty + action | pick_key | 3005 | 10K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | Empty + action | pick_key | 3006 | 10K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | Empty + action | pick_key | 3007 | 10K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | Empty + action | pick_key | 3008 | 10K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | Empty + action | pick_key | 3007 | 25K | direction(K,Dir) | neighbor(Dir,K) | no | yes |
| Box World | Empty + action | pick_key | 3003 | 50K | direction(K,Dir) | — | no | yes |
| Box World | Empty + action | unlock | 3000 | 10K | — | at(Key,Location), at(L,Location), at(agent,Location), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed) | no | yes |
| Box World | Empty + action | unlock | 3001 | 10K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | Empty + action | unlock | 3002 | 10K | direction(L,Dir) | — | no | yes |
| Box World | Empty + action | unlock | 3003 | 10K | — | at(Key,Location), at(L,Location), at(agent,Location), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed) | no | yes |
| Box World | Empty + action | unlock | 3004 | 10K | locked(Key) | direction(Key,Dir), neighbor(Dir,Sensed) | no | no |
| Box World | Empty + action | unlock | 3005 | 10K | direction(L,Dir) | direction(Key,Dir) | no | yes |
| Box World | Empty + action | unlock | 3006 | 10K | — | direction(Key,Dir) | no | yes |
| Box World | Empty + action | unlock | 3007 | 10K | direction(L,Dir) | direction(Key,Dir) | no | yes |
| Box World | Empty + action | unlock | 3008 | 10K | direction(L,Dir) | direction(Key,Dir) | no | yes |
| Box World | Empty + action | unlock | 3009 | 10K | direction(L,Dir), locked(Key) | direction(Key,Dir), neighbor(Dir,Sensed) | no | yes |
| Box World | Empty + action | unlock | 3000 | 25K | direction(Key,Dir) | — | no | yes |
| Box World | Empty + action | unlock | 3001 | 25K | direction(Key,Dir) | — | no | yes |
| Box World | Empty + action | unlock | 3002 | 25K | direction(L,Dir) | — | no | yes |
| Box World | Empty + action | unlock | 3003 | 25K | direction(Key,Dir) | — | no | yes |
| Box World | Empty + action | unlock | 3004 | 25K | direction(L,Dir) | neighbor(Dir,Sensed) | no | no |
| Box World | Empty + action | unlock | 3005 | 25K | locked(Key) | direction(Key,Dir) | no | yes |
| Box World | Empty + action | unlock | 3006 | 25K | — | direction(Key,Dir) | no | yes |
| Box World | Empty + action | unlock | 3007 | 25K | — | direction(Key,Dir) | no | yes |
| Box World | Empty + action | unlock | 3008 | 25K | direction(L,Dir) | — | no | yes |
| Box World | Empty + action | unlock | 3000 | 50K | direction(Key,Dir) | neighbor(Dir,Sensed) | yes | yes |
| Box World | Empty + action | unlock | 3001 | 50K | direction(Key,Dir) | — | yes | yes |
| Box World | Empty + action | unlock | 3002 | 50K | direction(Key,Dir), locked(Key) | — | no | yes |
| Box World | Empty + action | unlock | 3003 | 50K | direction(Key,Dir) | — | no | yes |
| Box World | Empty + action | unlock | 3006 | 50K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | Empty + action | unlock | 3007 | 50K | direction(L,Dir) | neighbor(Dir,Sensed) | no | yes |
| Box World | Ours | pick_key | 3000 | 10K | direction(K,Dir) | neighbor(Dir,Sensed) | no | no |
| Box World | Ours | pick_key | 3002 | 10K | direction(K,Dir) | neighbor(Dir,Sensed) | no | yes |
| Box World | Ours | pick_key | 3004 | 10K | direction(K,Dir) | neighbor(Dir,Sensed) | no | yes |
| Box World | Ours | pick_key | 3005 | 10K | direction(K,Dir) | neighbor(Dir,Sensed) | no | yes |
| Box World | Ours | pick_key | 3006 | 10K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | Ours | pick_key | 3008 | 10K | direction(K,Dir) | neighbor(Dir,Sensed) | no | yes |
| Box World | Ours | pick_key | 3009 | 10K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | Ours | pick_key | 3006 | 25K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | Ours | pick_key | 3000 | 50K | direction(K,Dir) | — | yes | no |
| Box World | Ours | pick_key | 3002 | 50K | direction(K,Dir) | — | no | yes |
| Box World | Ours | pick_key | 3009 | 50K | direction(K,Dir) | — | no | yes |
| Box World | Ours | unlock | 3000 | 10K | direction(L,Dir) | — | no | no |
| Box World | Ours | unlock | 3002 | 10K | — | direction(Key,Dir) | no | yes |
| Box World | Ours | unlock | 3003 | 10K | at(L,Location), direction(L,Dir) | direction(Key,Dir) | no | yes |
| Box World | Ours | unlock | 3004 | 10K | — | direction(Key,Dir), direction(L,Dir) | no | yes |
| Box World | Ours | unlock | 3005 | 10K | — | direction(Key,Dir) | no | yes |
| Box World | Ours | unlock | 3006 | 10K | — | direction(Key,Dir) | no | yes |
| Box World | Ours | unlock | 3007 | 10K | direction(L,Dir) | neighbor(Dir,Key) | no | yes |
| Box World | Ours | unlock | 3008 | 10K | — | direction(Key,Dir), neighbor(Dir,Key) | no | yes |
| Box World | Ours | unlock | 3009 | 10K | — | direction(L,Dir) | no | yes |
| Box World | Ours | unlock | 3000 | 25K | direction(Key,Dir) | — | no | no |
| Box World | Ours | unlock | 3001 | 25K | direction(Key,Dir) | direction(L,Dir), neighbor(Dir,Sensed) | no | yes |
| Box World | Ours | unlock | 3002 | 25K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | Ours | unlock | 3003 | 25K | direction(L,Dir) | — | no | yes |
| Box World | Ours | unlock | 3004 | 25K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | Ours | unlock | 3006 | 25K | direction(L,Dir) | — | no | yes |
| Box World | Ours | unlock | 3007 | 25K | direction(Key,Dir), direction(L,Dir) | — | no | yes |
| Box World | Ours | unlock | 3008 | 25K | direction(L,Dir) | — | no | yes |
| Box World | Ours | unlock | 3009 | 25K | direction(Key,Dir) | direction(L,Dir) | no | yes |
| Box World | Ours | unlock | 3000 | 50K | direction(Key,Dir) | — | yes | no |
| Box World | Ours | unlock | 3001 | 50K | direction(Key,Dir) | direction(L,Dir) | no | yes |
| Box World | Ours | unlock | 3002 | 50K | direction(L,Dir) | — | no | yes |
| Box World | Ours | unlock | 3007 | 50K | direction(Key,Dir), direction(L,Dir) | — | no | yes |
| Box World | Ours | unlock | 3008 | 50K | direction(L,Dir) | — | no | yes |
| Box World | PDDL | pick_key | 3000 | 10K | direction(K,Dir) | neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | pick_key | 3001 | 10K | direction(K,Dir) | neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | pick_key | 3002 | 10K | direction(K,Dir) | neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | pick_key | 3003 | 10K | direction(K,Dir) | neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | pick_key | 3004 | 10K | direction(K,Dir) | neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | pick_key | 3005 | 10K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | pick_key | 3006 | 10K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | pick_key | 3007 | 10K | direction(K,Dir) | — | no | yes |
| Box World | PDDL | pick_key | 3008 | 10K | direction(K,Dir) | neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | pick_key | 3009 | 10K | direction(K,Dir) | — | no | yes |
| Box World | PDDL | pick_key | 3005 | 25K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | pick_key | 3007 | 25K | direction(K,Dir) | — | no | yes |
| Box World | PDDL | pick_key | 3008 | 25K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | pick_key | 3009 | 25K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | pick_key | 3000 | 50K | direction(K,Dir) | — | no | yes |
| Box World | PDDL | pick_key | 3003 | 50K | direction(K,Dir) | — | no | yes |
| Box World | PDDL | unlock | 3000 | 10K | — | direction(Key,Dir), neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | unlock | 3001 | 10K | direction(L,Dir) | — | no | yes |
| Box World | PDDL | unlock | 3002 | 10K | — | direction(Key,Dir) | no | yes |
| Box World | PDDL | unlock | 3003 | 10K | at(L,Location), color(Key,Sensed), color(L,Sensed), direction(L,Dir), inside(L,Key), own(Key) | direction(Key,Dir), neighbor(Dir,L) | no | yes |
| Box World | PDDL | unlock | 3004 | 10K | — | direction(Key,Dir), direction(L,Dir) | no | yes |
| Box World | PDDL | unlock | 3005 | 10K | — | direction(Key,Dir) | no | yes |
| Box World | PDDL | unlock | 3006 | 10K | — | direction(Key,Dir) | no | yes |
| Box World | PDDL | unlock | 3007 | 10K | — | direction(Key,Dir) | no | yes |
| Box World | PDDL | unlock | 3008 | 10K | — | direction(Key,Dir), neighbor(Dir,Key) | no | yes |
| Box World | PDDL | unlock | 3009 | 10K | — | direction(Key,Dir) | no | yes |
| Box World | PDDL | unlock | 3001 | 25K | direction(Key,Dir) | neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | unlock | 3002 | 25K | — | direction(Key,Dir) | no | yes |
| Box World | PDDL | unlock | 3003 | 25K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | unlock | 3005 | 25K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | unlock | 3006 | 25K | — | direction(Key,Dir) | no | yes |
| Box World | PDDL | unlock | 3007 | 25K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | unlock | 3008 | 25K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | unlock | 3009 | 25K | — | neighbor(Dir,Sensed) | no | yes |
| Box World | PDDL | unlock | 3001 | 50K | direction(Key,Dir) | — | no | yes |
| Box World | PDDL | unlock | 3002 | 50K | direction(L,Dir) | — | yes | yes |
| Box World | PDDL | unlock | 3005 | 50K | — | direction(Key,Dir) | no | yes |

### Agreement across starts: seeds where the three starts end with the same final φ (full_state off)

| setting | operator | 10K | 25K | 50K | 100K |
|---|---|---|---|---|---|
| Taxi 2p | pickup | 2/10 | 0/10 | 0/10 | 0/10 |
| Taxi 2p | drop | 9/10 | 10/10 | 10/10 | 10/10 |
| Taxi 3p | pickup | 2/10 | 0/10 | 0/10 | 0/10 |
| Taxi 3p | drop | 10/10 | 10/10 | 10/10 | 10/10 |
| Office | pickup | 10/10 | 10/10 | 10/10 | 10/10 |
| Office | deliver | 10/10 | 10/10 | 10/10 | 10/10 |
| Office, random items | pickup | 1/10 | 8/10 | 10/10 | 10/10 |
| Office, random items | deliver | 0/10 | 2/10 | 6/10 | 9/10 |
| Box World | pick_key | 1/10 | 4/10 | 7/10 | 9/10 |
| Box World | unlock | 0/10 | 0/10 | 0/10 | 0/10 |

### Link to success: Taxi, N = 10K, Empty + action and LLM starts (full_state off)

Open ties: ties left open by the chosen candidate at the last iteration (both operators).

| setting | start | reached 0.9 | seeds | key missing | open ties at the last iteration | iterations | stop |
|---|---|---|---|---|---|---|---|
| Taxi 2p | Empty + action | yes | 3001, 3002, 3003, 3006 | 8 [8–9] | 0 [0–0] | 3 [3–4] | no_change 4 |
| Taxi 2p | Empty + action | no | 3000, 3004, 3005, 3007, 3008, 3009 | 8 [8–11] | 0 [0–0] | 2 [2–3] | no_change 6 |
| Taxi 2p | Ours | yes | 3001, 3002, 3003, 3006 | 3 [3–3] | 0 [0–0] | 3 [3–4] | no_change 4 |
| Taxi 2p | Ours | no | 3000, 3004, 3005, 3007, 3008, 3009 | 3 [3–5] | 0 [0–0] | 2 [2–3] | no_change 6 |
| Taxi 3p | Empty + action | yes | 3001, 3004, 3006 | 8 [8–9] | 0 [0–0] | 3 [3–4] | no_change 3 |
| Taxi 3p | Empty + action | no | 3000, 3002, 3003, 3005, 3007, 3008, 3009 | 8 [8–8] | 0 [0–0] | 2 [2–4] | no_change 7 |
| Taxi 3p | Ours | yes | 3001, 3004, 3006 | 3 [3–3] | 0 [0–0] | 3 [3–4] | no_change 3 |
| Taxi 3p | Ours | no | 3000, 3002, 3003, 3005, 3007, 3008, 3009 | 3 [3–4] | 0 [0–0] | 2 [2–4] | no_change 7 |

Per seed:

| setting | start | seed | reached 0.9 | key missing | open ties | iterations | stop |
|---|---|---|---|---|---|---|---|
| Taxi 2p | Empty + action | 3001 | yes | 8 | 0 | 4 | no_change |
| Taxi 2p | Empty + action | 3002 | yes | 8 | 0 | 3 | no_change |
| Taxi 2p | Empty + action | 3003 | yes | 9 | 0 | 3 | no_change |
| Taxi 2p | Empty + action | 3006 | yes | 8 | 0 | 3 | no_change |
| Taxi 2p | Empty + action | 3000 | no | 8 | 0 | 2 | no_change |
| Taxi 2p | Empty + action | 3004 | no | 11 | 0 | 3 | no_change |
| Taxi 2p | Empty + action | 3005 | no | 8 | 0 | 2 | no_change |
| Taxi 2p | Empty + action | 3007 | no | 8 | 0 | 2 | no_change |
| Taxi 2p | Empty + action | 3008 | no | 8 | 0 | 2 | no_change |
| Taxi 2p | Empty + action | 3009 | no | 8 | 0 | 3 | no_change |
| Taxi 2p | Ours | 3001 | yes | 3 | 0 | 4 | no_change |
| Taxi 2p | Ours | 3002 | yes | 3 | 0 | 3 | no_change |
| Taxi 2p | Ours | 3003 | yes | 3 | 0 | 3 | no_change |
| Taxi 2p | Ours | 3006 | yes | 3 | 0 | 3 | no_change |
| Taxi 2p | Ours | 3000 | no | 3 | 0 | 2 | no_change |
| Taxi 2p | Ours | 3004 | no | 5 | 0 | 3 | no_change |
| Taxi 2p | Ours | 3005 | no | 3 | 0 | 2 | no_change |
| Taxi 2p | Ours | 3007 | no | 3 | 0 | 2 | no_change |
| Taxi 2p | Ours | 3008 | no | 3 | 0 | 2 | no_change |
| Taxi 2p | Ours | 3009 | no | 3 | 0 | 3 | no_change |
| Taxi 3p | Empty + action | 3001 | yes | 9 | 0 | 3 | no_change |
| Taxi 3p | Empty + action | 3004 | yes | 8 | 0 | 4 | no_change |
| Taxi 3p | Empty + action | 3006 | yes | 8 | 0 | 3 | no_change |
| Taxi 3p | Empty + action | 3000 | no | 8 | 0 | 2 | no_change |
| Taxi 3p | Empty + action | 3002 | no | 8 | 0 | 2 | no_change |
| Taxi 3p | Empty + action | 3003 | no | 8 | 0 | 4 | no_change |
| Taxi 3p | Empty + action | 3005 | no | 8 | 0 | 2 | no_change |
| Taxi 3p | Empty + action | 3007 | no | 8 | 0 | 2 | no_change |
| Taxi 3p | Empty + action | 3008 | no | 8 | 0 | 3 | no_change |
| Taxi 3p | Empty + action | 3009 | no | 8 | 0 | 3 | no_change |
| Taxi 3p | Ours | 3001 | yes | 3 | 0 | 3 | no_change |
| Taxi 3p | Ours | 3004 | yes | 3 | 0 | 4 | no_change |
| Taxi 3p | Ours | 3006 | yes | 3 | 0 | 3 | no_change |
| Taxi 3p | Ours | 3000 | no | 3 | 0 | 2 | no_change |
| Taxi 3p | Ours | 3002 | no | 3 | 0 | 2 | no_change |
| Taxi 3p | Ours | 3003 | no | 4 | 0 | 4 | no_change |
| Taxi 3p | Ours | 3005 | no | 3 | 0 | 2 | no_change |
| Taxi 3p | Ours | 3007 | no | 3 | 0 | 2 | no_change |
| Taxi 3p | Ours | 3008 | no | 3 | 0 | 3 | no_change |
| Taxi 3p | Ours | 3009 | no | 3 | 0 | 3 | no_change |

