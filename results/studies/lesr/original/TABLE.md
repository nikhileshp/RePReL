# Original LESR, run 0 of each domain

Whole task within 300 steps on 32 new maps of the training sizes. LESR and TD3: 100k and 300k steps in place of the paper's 800k and 1M.

| Domain | Random actions | TD3, plain state | with noise | LESR, original | with noise | Ours |
|---|---|---|---|---|---|---|
| goldminer | 0.43 [0.43, 0.43] | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.02] | 0.57 [0.51, 0.62] | 0.77 [0.68, 0.85] | 0.99 [0.97, 1.00] |
| craftworld | 0.36 [0.36, 0.36] | 0.02 [0.00, 0.06] | 0.08 [0.01, 0.15] | 0.58 [0.04, 0.90] | 0.65 [0.07, 0.99] | 0.97 [0.95, 0.98] |

Mean and [lowest, highest] network or run. With noise: the exploration noise of LESR's own training (0.1); the numbers without it are the main ones.

One run per domain (3 final networks each); runs 1 and 2 were not started. 68 Haiku calls. The features of the final networks contain an exact planner of the whole task, see SEARCH.md.
