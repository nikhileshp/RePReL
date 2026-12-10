# Box World D-FOCI vs the RePReL paper (Parts A-C read-only; D after approval)

## A6 prediction (committed before reading the 100K-step table sizes)

Disclosure: earlier on 2026-12-10 I saw the stored Box World runs' Q-table sizes at the END of
their 500K-step growing-batch runs (sum over operators, median): faithful D-FOCI (agent-at as
sensor reading) 1,345; D-FOCI with agent-at as position 6,256; full state 86,045. So this is not
a blind prediction for those numbers. Not yet read: the sizes after the first 100K-step segment
(`segments[0].table_sizes`) of the same runs, which is what A6 asks for.

Prediction for the table size after 100K steps (sum over operators, median over 10 seeds):
full state > 20,000; agent-at as position between 2,000 and 8,000; faithful between 500 and
2,000; ordering full state > position > faithful in 10/10 seeds.

A6 outcome: full state 21,067 [20,859–21,317], agent-at as position 3,948 [3,870–4,037], faithful
998 [979–1,018]; ordering 10/10. Held.

## Part D: spread-replay baseline (code committed; not run until approved)

`scripts/dynabs_spread_replay.py`. One learner, never rebuilt, T online steps (Ours 1d,
full_state on, same setting/N/seed: `steps_end` in `results/dynabs/fullstate_n/analysis/updates.csv`);
after every online update, k replay updates drawn uniformly from its own buffer (all transitions so
far), k = R - 1 by stochastic rounding, R = U_ours / T (`updates_end`). Seeds, schedule and
evaluation as the no-replay baseline (`[seed, FINAL_RUN]`); replay draws on their own generator.
Logs cumulative (online, replay) updates every 1,000 online steps and checks the total within 1%.
Kinds: `dfoci_spread`, `none_spread`, Box World `dfoci_faithful_spread` (Table 1 spec, agent-at as
the simulator's sensor reading, which matches the original code; see Part A). Output:
`results/dynabs/spread_replay/steps_<N>/`. Grid: Taxi 2p, 3p, Office, Box World x N 10K, 25K, 50K,
100K x seeds 3000-3009 x 2 kinds = 320 runs.

Checks before the grid (scratchpad, `--check-steps 20000`, not results): Box World faithful and
none at N = 100K (R = 21.0), Taxi 3p none at 100K (R = 16.0): totals within 1% of the target; about
45-50K updates per second, under 150 MB per run.

Predictions (the user's, to be scored):
1. dfoci_spread curves rise gradually, not as steps.
2. Taxi: dfoci_spread first reaches 0.9 within ±10K steps of the growing-batch (burst) version at
   the same N and seed.
3. Box World: faithful D-FOCI (spread) beats none (spread).

Scoring rules, fixed now: (1) no rise of >= 0.5 between consecutive evaluations in >= 9/10 seeds
per (setting, N) cell where the curve reaches 0.9; (2) per seed, |steps to 0.9 (spread) - steps to
0.9 (burst)| <= 10K, counted over seeds where both reach 0.9, held if >= 8/10 per cell;
(3) more seeds reach 0.9, or, at equal counts, lower median steps to 0.9, at each N.
