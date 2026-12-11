# Box World on one fixed pool: Ours' phi (iterations 0, 1, final) vs D-FOCI (RePReL)

Replaces the earlier per-iteration numbers (share of rows in conflicting groups, each iteration's own rows; now in `summary_own_rows.md`), which depended on each phi's own sample.

Pool: 20,000 environment steps, uniform random low-level actions (epsilon 1), planner as in training, seed 77000; the same rows for every phi. Rows per operator: pick_key 10,742, unlock 9,320.
Metric: (phi(s), action) groups with >= 5 rows; 5 rows drawn per group, 20 draws averaged; share of those groups whose drawn rows disagree. **Reward/ending aliased**: the drawn rows disagree on the reward or the ending. **Next abstract state unpredictable**: they disagree on the reward, the ending or phi(s') (rows that continue); a coarser phi has fewer next abstract states to disagree on, so this column is not a measure of reward aliasing. Median [min–max] over seeds. Columns 'groups ≥5' and 'rows covered': how much of the pool the metric sees.
Script: `scripts/dynabs_boxworld_aliasing_pool.py`.

## pick_key

| phi | N | stage | seeds | reward/ending aliased | next abstract state unpredictable | groups ≥5 | rows covered |
|---|---|---|---|---|---|---|---|
| D-FOCI (RePReL) | all | fixed | — | 0.000 | 0.523 | 572 | 0.85 |
| Ours (LLM start) | 10K | iteration 0 | 10 | 0.093 [0.000–0.093] | 0.093 [0.093–0.138] | 144 [144–772] | 1.000 [0.543–1.000] |
| Ours (LLM start) | 10K | iteration 1 | 10 | 0.000 [0.000–0.000] | 0.138 [0.138–0.138] | 772 [772–772] | 0.543 [0.543–0.543] |
| Ours (LLM start) | 10K | final | 10 | 0.000 [0.000–0.000] | 0.138 [0.138–0.138] | 772 [772–772] | 0.543 [0.543–0.543] |
| Ours (LLM start) | 25K | iteration 0 | 10 | 0.093 [0.000–0.093] | 0.093 [0.093–0.138] | 144 [144–772] | 1.000 [0.543–1.000] |
| Ours (LLM start) | 25K | iteration 1 | 10 | 0.000 [0.000–0.000] | 0.138 [0.138–0.138] | 772 [772–772] | 0.543 [0.543–0.543] |
| Ours (LLM start) | 25K | final | 10 | 0.000 [0.000–0.000] | 0.138 [0.138–0.138] | 772 [772–772] | 0.543 [0.543–0.543] |
| Ours (LLM start) | 50K | iteration 0 | 10 | 0.093 [0.000–0.093] | 0.093 [0.093–0.138] | 144 [144–772] | 1.000 [0.543–1.000] |
| Ours (LLM start) | 50K | iteration 1 | 10 | 0.000 [0.000–0.000] | 0.138 [0.138–0.138] | 772 [772–772] | 0.543 [0.543–0.543] |
| Ours (LLM start) | 50K | final | 10 | 0.000 [0.000–0.000] | 0.138 [0.138–0.138] | 772 [772–772] | 0.543 [0.543–0.543] |
| Ours (LLM start) | 100K | iteration 0 | 10 | 0.093 [0.000–0.093] | 0.093 [0.093–0.138] | 144 [144–772] | 1.000 [0.543–1.000] |
| Ours (LLM start) | 100K | iteration 1 | 10 | 0.000 [0.000–0.000] | 0.138 [0.138–0.138] | 772 [772–772] | 0.543 [0.543–0.543] |
| Ours (LLM start) | 100K | final | 10 | 0.000 [0.000–0.000] | 0.138 [0.138–0.138] | 772 [772–772] | 0.543 [0.543–0.543] |
| Ours (PDDL start) | 10K | iteration 0 | 10 | 0.093 [0.093–0.093] | 0.093 [0.093–0.093] | 144 [144–144] | 1.000 [1.000–1.000] |
| Ours (PDDL start) | 10K | iteration 1 | 10 | 0.000 [0.000–0.000] | 0.138 [0.138–0.381] | 772 [558–772] | 0.543 [0.543–0.879] |
| Ours (PDDL start) | 10K | final | 10 | 0.000 [0.000–0.000] | 0.138 [0.138–0.138] | 772 [772–772] | 0.543 [0.543–0.543] |
| Ours (PDDL start) | 25K | iteration 0 | 10 | 0.093 [0.093–0.093] | 0.093 [0.093–0.093] | 144 [144–144] | 1.000 [1.000–1.000] |
| Ours (PDDL start) | 25K | iteration 1 | 10 | 0.000 [0.000–0.000] | 0.138 [0.138–0.138] | 772 [772–772] | 0.543 [0.543–0.543] |
| Ours (PDDL start) | 25K | final | 10 | 0.000 [0.000–0.000] | 0.138 [0.138–0.138] | 772 [772–772] | 0.543 [0.543–0.543] |
| Ours (PDDL start) | 50K | iteration 0 | 10 | 0.093 [0.093–0.093] | 0.093 [0.093–0.093] | 144 [144–144] | 1.000 [1.000–1.000] |
| Ours (PDDL start) | 50K | iteration 1 | 10 | 0.000 [0.000–0.000] | 0.138 [0.138–0.138] | 772 [772–772] | 0.543 [0.543–0.543] |
| Ours (PDDL start) | 50K | final | 10 | 0.000 [0.000–0.000] | 0.138 [0.138–0.138] | 772 [772–772] | 0.543 [0.543–0.543] |
| Ours (PDDL start) | 100K | iteration 0 | 10 | 0.093 [0.093–0.093] | 0.093 [0.093–0.093] | 144 [144–144] | 1.000 [1.000–1.000] |
| Ours (PDDL start) | 100K | iteration 1 | 10 | 0.000 [0.000–0.000] | 0.138 [0.138–0.138] | 772 [772–772] | 0.543 [0.543–0.543] |
| Ours (PDDL start) | 100K | final | 10 | 0.000 [0.000–0.000] | 0.138 [0.138–0.138] | 772 [772–772] | 0.543 [0.543–0.543] |

## unlock

| phi | N | stage | seeds | reward/ending aliased | next abstract state unpredictable | groups ≥5 | rows covered |
|---|---|---|---|---|---|---|---|
| D-FOCI (RePReL) | all | fixed | — | 0.000 | 0.497 | 345 | 0.92 |
| Ours (LLM start) | 10K | iteration 0 | 10 | 0.050 [0.050–0.051] | 0.050 [0.050–0.051] | 8 [8–189] | 1.000 [0.997–1.000] |
| Ours (LLM start) | 10K | iteration 1 | 10 | 0.000 [0.000–0.000] | 0.056 [0.056–0.114] | 673 [547–673] | 0.485 [0.387–0.485] |
| Ours (LLM start) | 10K | final | 10 | 0.000 [0.000–0.000] | 0.056 [0.056–0.114] | 673 [547–673] | 0.485 [0.387–0.485] |
| Ours (LLM start) | 25K | iteration 0 | 10 | 0.050 [0.050–0.051] | 0.050 [0.050–0.051] | 8 [8–189] | 1.000 [0.997–1.000] |
| Ours (LLM start) | 25K | iteration 1 | 10 | 0.000 [0.000–0.000] | 0.056 [0.056–0.114] | 673 [547–673] | 0.485 [0.387–0.485] |
| Ours (LLM start) | 25K | final | 10 | 0.000 [0.000–0.000] | 0.056 [0.056–0.114] | 673 [547–673] | 0.485 [0.387–0.485] |
| Ours (LLM start) | 50K | iteration 0 | 10 | 0.050 [0.050–0.051] | 0.050 [0.050–0.051] | 8 [8–189] | 1.000 [0.997–1.000] |
| Ours (LLM start) | 50K | iteration 1 | 10 | 0.000 [0.000–0.000] | 0.056 [0.056–0.056] | 673 [673–673] | 0.485 [0.485–0.485] |
| Ours (LLM start) | 50K | final | 10 | 0.000 [0.000–0.000] | 0.056 [0.056–0.056] | 673 [673–673] | 0.485 [0.485–0.485] |
| Ours (LLM start) | 100K | iteration 0 | 10 | 0.050 [0.050–0.051] | 0.050 [0.050–0.051] | 8 [8–189] | 1.000 [0.997–1.000] |
| Ours (LLM start) | 100K | iteration 1 | 10 | 0.000 [0.000–0.000] | 0.056 [0.056–0.056] | 673 [673–673] | 0.485 [0.485–0.485] |
| Ours (LLM start) | 100K | final | 10 | 0.000 [0.000–0.000] | 0.056 [0.056–0.056] | 673 [673–673] | 0.485 [0.485–0.485] |
| Ours (PDDL start) | 10K | iteration 0 | 10 | 0.051 [0.051–0.051] | 0.051 [0.051–0.051] | 189 [189–189] | 0.997 [0.997–0.997] |
| Ours (PDDL start) | 10K | iteration 1 | 10 | 0.000 [0.000–0.000] | 0.056 [0.056–0.056] | 673 [673–673] | 0.485 [0.485–0.485] |
| Ours (PDDL start) | 10K | final | 10 | 0.000 [0.000–0.000] | 0.056 [0.056–0.056] | 673 [673–673] | 0.485 [0.485–0.485] |
| Ours (PDDL start) | 25K | iteration 0 | 10 | 0.051 [0.051–0.051] | 0.051 [0.051–0.051] | 189 [189–189] | 0.997 [0.997–0.997] |
| Ours (PDDL start) | 25K | iteration 1 | 10 | 0.000 [0.000–0.000] | 0.056 [0.056–0.056] | 673 [673–673] | 0.485 [0.485–0.485] |
| Ours (PDDL start) | 25K | final | 10 | 0.000 [0.000–0.000] | 0.056 [0.056–0.056] | 673 [673–673] | 0.485 [0.485–0.485] |
| Ours (PDDL start) | 50K | iteration 0 | 10 | 0.051 [0.051–0.051] | 0.051 [0.051–0.051] | 189 [189–189] | 0.997 [0.997–0.997] |
| Ours (PDDL start) | 50K | iteration 1 | 10 | 0.000 [0.000–0.000] | 0.056 [0.056–0.056] | 673 [673–673] | 0.485 [0.485–0.485] |
| Ours (PDDL start) | 50K | final | 10 | 0.000 [0.000–0.000] | 0.056 [0.056–0.056] | 673 [673–673] | 0.485 [0.485–0.485] |
| Ours (PDDL start) | 100K | iteration 0 | 10 | 0.051 [0.051–0.051] | 0.051 [0.051–0.051] | 189 [189–189] | 0.997 [0.997–0.997] |
| Ours (PDDL start) | 100K | iteration 1 | 10 | 0.000 [0.000–0.000] | 0.056 [0.056–0.056] | 673 [673–673] | 0.485 [0.485–0.485] |
| Ours (PDDL start) | 100K | final | 10 | 0.000 [0.000–0.000] | 0.056 [0.056–0.056] | 673 [673–673] | 0.485 [0.485–0.485] |

## Final phi vs iteration-1 phi

| operator | start | N | runs | final = iteration 1 | variables removed (runs) | variables added (runs) |
|---|---|---|---|---|---|---|
| pick_key | Ours (LLM start) | 10K | 10 | 9 | own(K) (1) | direction(K,Dir) (1), neighbor(Dir,K) (1) |
| pick_key | Ours (LLM start) | 25K | 10 | 10 | — | — |
| pick_key | Ours (LLM start) | 50K | 10 | 10 | — | — |
| pick_key | Ours (LLM start) | 100K | 10 | 10 | — | — |
| pick_key | Ours (PDDL start) | 10K | 10 | 9 | — | at(K,Location) (1) |
| pick_key | Ours (PDDL start) | 25K | 10 | 10 | — | — |
| pick_key | Ours (PDDL start) | 50K | 10 | 10 | — | — |
| pick_key | Ours (PDDL start) | 100K | 10 | 10 | — | — |
| unlock | Ours (LLM start) | 10K | 10 | 10 | — | — |
| unlock | Ours (LLM start) | 25K | 10 | 10 | — | — |
| unlock | Ours (LLM start) | 50K | 10 | 9 | direction(L,Dir) (1) | — |
| unlock | Ours (LLM start) | 100K | 10 | 8 | direction(L,Dir) (2) | — |
| unlock | Ours (PDDL start) | 10K | 10 | 10 | — | — |
| unlock | Ours (PDDL start) | 25K | 10 | 10 | — | — |
| unlock | Ours (PDDL start) | 50K | 10 | 10 | — | — |
| unlock | Ours (PDDL start) | 100K | 10 | 10 | — | — |
