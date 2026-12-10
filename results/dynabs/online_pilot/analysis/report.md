# Per-step replay pilot: Taxi 2p, N = 25K, seeds 3000–3002

Evaluations every 1,000 steps (20 episodes). Steps to 0.9 chained over iterations and the final training, in thousands; median [min–max]. Old Ours (burst replay, LLM start, same seeds) steps to 0.9: 3000: 60.9K, 3001: 55.6K, 3002: 56.5K.

| kind | k | reached | steps to 0.9 (K) | wall (s) | online (K) | per-step replay (M) | rebuild (M) | iterations | jumps ≥ 0.3 a / b / c |
|---|---|---|---|---|---|---|---|---|---|
| Ours (LLM start) | 4 | 3/3 | 37.2 [35.2–39.0] | 75 [74–135] | 150.2 [150.2–201.3] | 0.60 [0.60–0.81] | 0.75 [0.75–2.54] | 2, 2, 4 | 2 / 0 / 2 |
| Ours (LLM start) | 16 | 3/3 | 34.0 [32.1–51.8] | 95 [92–152] | 151.1 [151.0–200.9] | 2.42 [2.42–3.21] | 0.77 [0.77–2.53] | 4, 2, 2 | 3 / 0 / 2 |
| Ours (LLM start) | 64 | 3/3 | 28.8 [26.8–29.7] | 160 [151–188] | 150.9 [150.7–175.6] | 9.66 [9.64–11.24] | 0.77 [0.76–1.52] | 2, 2, 3 | 3 / 0 / 1 |
| D-FOCI, spread | 4 | 3/3 | 31.1 [31.1–32.2] | 94 [86–94] | 151.3 [150.4–201.0] | 0.61 [0.60–0.80] | 0.00 [0.00–0.00] | — | 0 / 0 / 3 |
| D-FOCI, spread | 16 | 3/3 | 14.1 [13.2–15.1] | 83 [79–112] | 151.3 [150.4–201.0] | 2.42 [2.41–3.22] | 0.00 [0.00–0.00] | — | 0 / 0 / 4 |
| D-FOCI, spread | 64 | 3/3 | 10.0 [9.1–10.2] | 168 [157–218] | 151.3 [150.4–201.0] | 9.68 [9.62–12.86] | 0.00 [0.00–0.00] | — | 0 / 0 / 1 |

## Per run

| kind | k | seed | steps to 0.9 (K) | wall (s) | stop | phi changes (step: operator: ±variables) |
|---|---|---|---|---|---|---|
| Ours (LLM start) | 4 | 3000 | 39.0 | 74 | no_change | 25K (iteration 1): pickup: +at(P,Location), +at(taxi,Location); drop: +at(taxi,Location), +dest(P,Location) |
| D-FOCI, spread | 4 | 3000 | 31.1 | 94 |  |  |
| Ours (LLM start) | 4 | 3001 | 35.2 | 75 | no_change | 25K (iteration 1): pickup: +at(P,Location), +at(taxi,Location); drop: +at(taxi,Location), +dest(P,Location) |
| D-FOCI, spread | 4 | 3001 | 31.1 | 86 |  |  |
| Ours (LLM start) | 4 | 3002 | 37.2 | 135 | no_change | 26K (iteration 1): pickup: +at(P,Location), +at(taxi,Location), +delivered(P), +in(P,taxi); drop: +at(taxi,Location), +dest(P,Location) | 51K (iteration 2): pickup: −delivered(P), −in(P,taxi) |
| D-FOCI, spread | 4 | 3002 | 32.2 | 94 |  |  |
| Ours (LLM start) | 16 | 3000 | 51.8 | 152 | no_change | 26K (iteration 1): pickup: +at(taxi,Location); drop: +at(taxi,Location), +dest(P,Location) | 51K (iteration 2): pickup: +at(P,Location) |
| D-FOCI, spread | 16 | 3000 | 14.1 | 112 |  |  |
| Ours (LLM start) | 16 | 3001 | 32.1 | 92 | no_change | 26K (iteration 1): pickup: +at(P,Location), +at(taxi,Location); drop: +at(taxi,Location), +dest(P,Location) |
| D-FOCI, spread | 16 | 3001 | 13.2 | 79 |  |  |
| Ours (LLM start) | 16 | 3002 | 34.0 | 95 | no_change | 26K (iteration 1): pickup: +at(P,Location), +at(taxi,Location); drop: +at(taxi,Location), +dest(P,Location) |
| D-FOCI, spread | 16 | 3002 | 15.1 | 83 |  |  |
| Ours (LLM start) | 64 | 3000 | 29.7 | 160 | no_change | 26K (iteration 1): pickup: +at(P,Location), +at(taxi,Location); drop: +at(taxi,Location), +dest(P,Location) |
| D-FOCI, spread | 64 | 3000 | 10.0 | 218 |  |  |
| Ours (LLM start) | 64 | 3001 | 26.8 | 151 | no_change | 26K (iteration 1): pickup: +at(P,Location), +at(taxi,Location); drop: +at(taxi,Location), +dest(P,Location) |
| D-FOCI, spread | 64 | 3001 | 10.2 | 168 |  |  |
| Ours (LLM start) | 64 | 3002 | 28.8 | 188 | no_change | 26K (iteration 1): pickup: +at(P,Location), +at(taxi,Location); drop: +at(taxi,Location), +dest(P,Location) |
| D-FOCI, spread | 64 | 3002 | 9.1 | 157 |  |  |

**Recommended k = 64**: the smallest k whose D-FOCI median steps to 0.9 (10.0K) is within 10% of the best (10.0K). Medians by k: k=4: 31.1K, k=16: 14.1K, k=64: 10.0K.
