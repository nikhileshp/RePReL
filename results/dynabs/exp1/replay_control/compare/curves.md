# Ours against the replay-control baselines

Script: `scripts/dynabs_replay_compare.py` (stored records only).

## Part 1. Steps to success ≥ 0.9 and area under the success curve

Median [min–max] over seeds 3000-3009. Steps in thousands of environment steps; runs that never reach 0.9 are counted and left out of the steps column. Area = mean success over the matched budget B.

| setting | B | method | final success | reached 0.9 | steps to 0.9 (K) | area |
|---|---|---|---|---|---|---|
| taxi_p1 | 300K | Ours (1d) | 1.00 [1.00–1.00] | 10/10 | 110 [105–125] | 0.64 [0.59–0.65] |
| taxi_p1 | 300K | Full state | 1.00 [1.00–1.00] | 10/10 | 105 [105–106] | 0.66 [0.66–0.67] |
| taxi_p1 | 300K | D-FOCI | 1.00 [1.00–1.00] | 10/10 | 90 [85–95] | 0.74 [0.74–0.75] |
| taxi_p1 | 300K | LLM only | 0.00 [0.00–0.00] | 0/10 | — | 0.00 [0.00–0.00] |
| taxi_p2 | 300K | Ours (1d) | 1.00 [1.00–1.00] | 10/10 | 106 [105–111] | 0.65 [0.64–0.65] |
| taxi_p2 | 300K | Full state | 0.05 [0.00–0.15] | 0/10 | — | 0.02 [0.01–0.03] |
| taxi_p2 | 300K | D-FOCI | 1.00 [1.00–1.00] | 10/10 | 100 [95–105] | 0.71 [0.69–0.72] |
| taxi_p2 | 300K | LLM only | 0.00 [0.00–0.00] | 0/10 | — | 0.00 [0.00–0.00] |
| taxi_p3 | 400K | Ours (1d) | 1.00 [1.00–1.00] | 10/10 | 105 [105–206] | 0.74 [0.49–0.74] |
| taxi_p3 | 400K | Full state | 0.00 [0.00–0.00] | 0/10 | — | 0.00 [0.00–0.01] |
| taxi_p3 | 400K | D-FOCI | 1.00 [1.00–1.00] | 10/10 | 105 [100–106] | 0.77 [0.75–0.78] |
| taxi_p3 | 400K | LLM only | 0.00 [0.00–0.00] | 0/10 | — | 0.00 [0.00–0.00] |
| office | 300K | Ours (1d) | 1.00 [1.00–1.00] | 10/10 | 105 [50–105] | 0.65 [0.65–0.86] |
| office | 300K | Full state | 1.00 [1.00–1.00] | 10/10 | 140 [110–180] | 0.59 [0.54–0.62] |
| office | 300K | D-FOCI | 1.00 [1.00–1.00] | 10/10 | 45 [35–50] | 0.90 [0.88–0.91] |
| office | 300K | LLM only | 0.00 [0.00–1.00] | 4/10 | 55 [50–60] | 0.00 [0.00–0.86] |
| boxworld | 500K | Ours (1d) | 0.85 [0.75–0.95] | 10/10 | 110 [105–130] | 0.67 [0.67–0.68] |
| boxworld | 500K | Full state | 0.85 [0.65–0.95] | 9/10 | 320 [205–430] | 0.55 [0.53–0.56] |
| boxworld | 500K | D-FOCI | 0.68 [0.40–0.80] | 10/10 | 293 [110–410] | 0.58 [0.56–0.60] |
| boxworld | 500K | LLM only | 0.00 [0.00–0.05] | 0/10 | — | 0.00 [0.00–0.01] |
