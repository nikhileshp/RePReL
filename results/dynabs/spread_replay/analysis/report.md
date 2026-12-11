# Spread replay against Ours, per setting and N

Spread replay: one learner, never rebuilt, Ours' online steps T; after each online update, k replay updates drawn uniformly from its own buffer, so the cumulative Q-updates at T match the matching Ours run (LLM start, full_state on). Steps to 0.9: first evaluation with success ≥ 0.9, in thousands, median [min–max] over the runs that reached it. Q-updates at T: online plus replay, in millions. Growing batch: D-FOCI with Ours' segments and 10 sweeps over all stored transitions before each segment. Box World D-FOCI is the RePReL rule (agent-at as the simulator's sensor reading); its growing-batch reference exists only at 100K.

## Predictions

1. **Failed**: D-FOCI spread rises gradually in 1/12 cells (cells with at least one run reaching 0.9). Largest rise between consecutive evaluations, all D-FOCI spread runs: median 0.50 [0.00–1.00]. Failed in: Taxi, 2 passengers 25K (2/4 smooth); Taxi, 2 passengers 50K (3/10 smooth); Taxi, 2 passengers 100K (1/10 smooth); Taxi, 3 passengers 25K (1/4 smooth); Taxi, 3 passengers 50K (0/10 smooth); Taxi, 3 passengers 100K (3/10 smooth); Office World 50K (2/10 smooth); Office World 100K (7/10 smooth); Box World 25K (0/1 smooth); Box World 50K (6/8 smooth); Box World 100K (7/10 smooth).
2. **Failed** in 1/7 Taxi cells. Taxi, 2 passengers 10K: 1/1 within 10K, median spread − growing batch -6.7K (held); Taxi, 2 passengers 25K: 1/4 within 10K, median spread − growing batch -10.7K (failed); Taxi, 2 passengers 50K: 0/10 within 10K, median spread − growing batch -30.9K (failed); Taxi, 2 passengers 100K: 0/10 within 10K, median spread − growing batch -80.0K (failed); Taxi, 3 passengers 25K: 0/4 within 10K, median spread − growing batch -13.3K (failed); Taxi, 3 passengers 50K: 0/10 within 10K, median spread − growing batch -30.6K (failed); Taxi, 3 passengers 100K: 0/10 within 10K, median spread − growing batch -82.6K (failed).
3. **Failed** (held at 3/4 N). 10K: RePReL 0/10, full state 0/10 (failed); 25K: RePReL 1/10, full state 1/10 (held); 50K: RePReL 8/10, full state 2/10 (held); 100K: RePReL 10/10, full state 10/10 (held).

## Taxi, 2 passengers

| N | method | reached 0.9 | steps to 0.9 (K) | Q-updates at T (M) | within 1% of Ours |
|---|---|---|---|---|---|
| 10K | Ours (LLM start) | 5/10 | 46.1 [35.4–50.6] | 0.58 [0.42–1.70] |  |
| 10K | Ours (PDDL start) | 10/10 | 25.8 [25.1–30.9] | 0.43 [0.42–0.74] |  |
| 10K | D-FOCI, spread replay | 1/1 | 20.0 [20.0–20.0] | 1.70 [1.70–1.70] | 1/1 |
| 10K | Full state, spread replay | 0/1 | — | 1.71 [1.71–1.71] | 1/1 |
| 10K | D-FOCI, growing batch (reference) | 10/10 | 25.8 [25.2–30.9] | 0.59 [0.42–1.74] |  |
| 25K | Ours (LLM start) | 10/10 | 56.3 [55.0–76.0] | 1.68 [0.90–2.73] |  |
| 25K | Ours (PDDL start) | 10/10 | 30.7 [30.4–35.6] | 0.91 [0.91–1.70] |  |
| 25K | D-FOCI, spread replay | 4/4 | 20.1 [20.0–25.1] | 2.72 [1.69–2.73] | 4/4 |
| 25K | Full state, spread replay | 0/4 | — | 2.73 [1.69–2.74] | 4/4 |
| 25K | D-FOCI, growing batch (reference) | 10/10 | 30.7 [30.4–35.6] | 1.70 [0.91–2.76] |  |
| 50K | Ours (LLM start) | 10/10 | 63.0 [55.2–105.2] | 1.72 [1.70–3.28] |  |
| 50K | Ours (PDDL start) | 10/10 | 55.2 [55.1–55.6] | 1.71 [1.70–3.26] |  |
| 50K | D-FOCI, spread replay | 10/10 | 25.0 [15.4–25.2] | 1.72 [1.70–3.28] | 10/10 |
| 50K | Full state, spread replay | 0/10 | — | 1.72 [1.70–3.28] | 10/10 |
| 50K | D-FOCI, growing batch (reference) | 10/10 | 55.6 [55.2–56.6] | 1.72 [1.70–3.30] |  |
| 100K | Ours (LLM start) | 10/10 | 105.5 [105.1–111.1] | 3.31 [3.30–6.43] |  |
| 100K | Ours (PDDL start) | 10/10 | 100.1 [95.0–105.3] | 3.30 [3.30–3.30] |  |
| 100K | D-FOCI, spread replay | 10/10 | 22.5 [10.1–25.2] | 3.31 [3.30–6.43] | 10/10 |
| 100K | Full state, spread replay | 0/10 | — | 3.31 [3.30–6.43] | 10/10 |
| 100K | D-FOCI, growing batch (reference) | 10/10 | 100.1 [95.0–105.3] | 3.30 [3.30–3.30] |  |

## Taxi, 3 passengers

| N | method | reached 0.9 | steps to 0.9 (K) | Q-updates at T (M) | within 1% of Ours |
|---|---|---|---|---|---|
| 10K | Ours (LLM start) | 4/10 | 38.7 [35.5–40.8] | 0.73 [0.42–0.76] |  |
| 10K | Ours (PDDL start) | 10/10 | 26.2 [25.1–35.9] | 0.59 [0.42–0.74] |  |
| 10K | D-FOCI, growing batch (reference) | 10/10 | 26.2 [25.1–35.3] | 0.74 [0.42–0.78] |  |
| 25K | Ours (LLM start) | 8/10 | 58.3 [55.1–81.2] | 1.69 [0.90–2.72] |  |
| 25K | Ours (PDDL start) | 10/10 | 36.2 [30.4–55.8] | 0.91 [0.90–0.92] |  |
| 25K | D-FOCI, spread replay | 4/4 | 20.2 [20.1–25.1] | 2.72 [2.71–2.72] | 4/4 |
| 25K | Full state, spread replay | 0/4 | — | 2.73 [2.72–2.74] | 4/4 |
| 25K | D-FOCI, growing batch (reference) | 10/10 | 36.2 [30.4–56.2] | 1.71 [0.92–2.76] |  |
| 50K | Ours (LLM start) | 10/10 | 92.6 [55.1–105.8] | 3.25 [1.70–3.27] |  |
| 50K | Ours (PDDL start) | 10/10 | 55.6 [55.2–55.8] | 1.71 [1.70–1.72] |  |
| 50K | D-FOCI, spread replay | 10/10 | 25.1 [20.1–30.2] | 3.25 [1.70–3.27] | 10/10 |
| 50K | Full state, spread replay | 0/10 | — | 3.26 [1.70–3.27] | 10/10 |
| 50K | D-FOCI, growing batch (reference) | 10/10 | 55.6 [55.2–55.8] | 3.27 [1.70–3.28] |  |
| 100K | Ours (LLM start) | 10/10 | 105.1 [105.1–205.8] | 3.30 [3.30–6.42] |  |
| 100K | Ours (PDDL start) | 10/10 | 105.2 [100.1–105.6] | 3.30 [3.30–3.31] |  |
| 100K | D-FOCI, spread replay | 10/10 | 22.7 [20.1–25.3] | 3.30 [3.30–6.42] | 10/10 |
| 100K | Full state, spread replay | 0/10 | — | 3.31 [3.30–6.43] | 10/10 |
| 100K | D-FOCI, growing batch (reference) | 10/10 | 105.2 [100.1–105.6] | 6.41 [6.40–6.41] |  |

## Office World

| N | method | reached 0.9 | steps to 0.9 (K) | Q-updates at T (M) | within 1% of Ours |
|---|---|---|---|---|---|
| 10K | Ours (LLM start) | 10/10 | 15.3 [15.1–20.3] | 0.42 [0.42–0.43] |  |
| 10K | Ours (PDDL start) | 10/10 | 15.3 [15.1–20.5] | 0.43 [0.42–0.43] |  |
| 10K | D-FOCI, growing batch (reference) | 10/10 | 15.4 [15.2–25.6] | 0.43 [0.43–0.43] |  |
| 25K | Ours (LLM start) | 10/10 | 30.3 [30.0–30.4] | 0.90 [0.90–0.91] |  |
| 25K | Ours (PDDL start) | 10/10 | 30.2 [30.0–30.3] | 0.90 [0.90–0.91] |  |
| 25K | D-FOCI, growing batch (reference) | 10/10 | 30.4 [30.1–30.6] | 0.91 [0.90–0.91] |  |
| 50K | Ours (LLM start) | 10/10 | 55.3 [50.0–55.4] | 1.70 [1.70–1.71] |  |
| 50K | Ours (PDDL start) | 10/10 | 45.1 [35.1–50.1] | 1.70 [1.70–1.70] |  |
| 50K | D-FOCI, spread replay | 10/10 | 10.1 [10.0–10.2] | 1.70 [1.70–1.71] | 10/10 |
| 50K | Full state, spread replay | 10/10 | 85.2 [55.2–100.0] | 1.70 [1.70–1.71] | 10/10 |
| 50K | D-FOCI, growing batch (reference) | 10/10 | 45.1 [35.1–50.1] | 1.71 [1.70–1.71] |  |
| 100K | Ours (LLM start) | 10/10 | 105.1 [50.0–105.4] | 3.30 [3.30–3.31] |  |
| 100K | Ours (PDDL start) | 10/10 | 45.1 [35.1–50.1] | 3.30 [3.30–3.30] |  |
| 100K | D-FOCI, spread replay | 10/10 | 10.0 [5.2–15.1] | 3.30 [3.30–3.31] | 10/10 |
| 100K | Full state, spread replay | 10/10 | 75.2 [55.1–90.0] | 3.30 [3.30–3.31] | 10/10 |
| 100K | D-FOCI, growing batch (reference) | 10/10 | 45.1 [35.1–50.1] | 3.30 [3.30–3.30] |  |

## Box World

| N | method | reached 0.9 | steps to 0.9 (K) | Q-updates at T (M) | within 1% of Ours |
|---|---|---|---|---|---|
| 10K | Ours (LLM start) | 8/10 | 45.5 [35.1–70.3] | 1.15 [1.14–2.28] |  |
| 10K | Ours (PDDL start) | 10/10 | 45.2 [30.2–100.3] | 1.15 [1.14–1.67] |  |
| 10K | D-FOCI (RePReL), spread replay | 0/1 | — | 2.28 [2.28–2.28] | 1/1 |
| 10K | Full state, spread replay | 0/1 | — | 2.28 [2.28–2.28] | 1/1 |
| 25K | Ours (LLM start) | 9/10 | 70.2 [50.2–115.3] | 2.71 [2.70–2.71] |  |
| 25K | Ours (PDDL start) | 10/10 | 67.7 [55.1–80.1] | 2.71 [2.70–2.71] |  |
| 25K | D-FOCI (RePReL), spread replay | 1/10 | 160.2 [160.2–160.2] | 2.71 [2.70–2.71] | 10/10 |
| 25K | Full state, spread replay | 1/10 | 170.0 [170.0–170.0] | 2.71 [2.70–2.71] | 10/10 |
| 50K | Ours (LLM start) | 10/10 | 72.6 [55.1–125.2] | 5.31 [5.30–5.31] |  |
| 50K | Ours (PDDL start) | 10/10 | 75.2 [55.1–110.2] | 5.31 [5.31–5.31] |  |
| 50K | D-FOCI (RePReL), spread replay | 8/10 | 207.5 [55.0–300.0] | 5.31 [5.30–5.31] | 10/10 |
| 50K | Full state, spread replay | 2/10 | 217.6 [190.1–245.0] | 5.31 [5.30–5.31] | 10/10 |
| 100K | Ours (LLM start) | 10/10 | 110.2 [105.1–130.1] | 10.51 [10.50–10.51] |  |
| 100K | Ours (PDDL start) | 10/10 | 120.2 [105.1–145.1] | 10.50 [10.50–10.51] |  |
| 100K | D-FOCI (RePReL), spread replay | 10/10 | 207.6 [110.0–395.2] | 10.51 [10.50–10.52] | 10/10 |
| 100K | Full state, spread replay | 10/10 | 300.1 [220.1–405.1] | 10.51 [10.50–10.51] | 10/10 |
| 100K | D-FOCI (RePReL), growing batch (reference) | 10/10 | 292.7 [110.1–410.2] | 10.51 [10.50–10.51] |  |

