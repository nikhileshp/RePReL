# Replay-control baselines at N = 10K, 25K, 50K (Part 2), predictions before data

Committed before any run of this batch. Approved by the user on 2026-12-10.

## Runs (250)

- Abstractions: D-FOCI and full state (`none`), trained by `scripts/dynabs_replay_control.py`
  (fixed abstraction, warm-started segments: 10 sweeps of batch Q-learning over every earlier
  step before each segment, domain schedule restarted per segment).
- Settings: Taxi 2p, Taxi 3p, Office, Box World; N = 10K, 25K, 50K; seeds 3000..3009.
- Segments per seed: exactly those of the matching Ours run (LLM start 1d, full_state on, same N
  and seed; `results/dynabs/fullstate_n/on/steps_<N>/runs/1d_<setting>_<seed>.json`): one per
  round with the round's recorded steps, then the final training; total = their sum
  (new option `--lengths`). Same per-segment procedure as `exp1/replay_control`, whose 100K
  segments coincide with Ours' rounds at N = 100K.
- Box World D-FOCI: the corrected spec `reprel/dfoci/boxworld_table1_agentpos.yaml`
  (every `agent-at(X)` of Table 1 read as `at(agent,X)`; nothing else changed; new option
  `--spec`), at N = 10K, 25K, 50K and also 100K (Ours' stored Table 2 split, about 500K steps).
  Checked before the batch: under the corrected spec each state keeps exactly one
  `at(agent,·)` atom where the old spec kept one `agent-at(·)`.
- Output: `results/dynabs/replay_control_n/steps_<N>/<abstraction>_<setting>_<seed>.json`
  (new folders); job list `results/dynabs/replay_control_n/jobs.txt` from
  `scripts/dynabs_replay_control_n_jobs.py`.
- Seen before these predictions: one smoke-test run (scratchpad, not kept), Box World corrected
  D-FOCI, N = 100K, seed 3000: success never reached 0.9 (best 0.65, final 0.35). P5 uses it.

## Reference (stored)

Steps to first 0.9 (thousands, median [min–max], runs reaching it), full_state on:

| setting | Ours 1d 10K | 25K | 50K | D-FOCI replay ctrl (100K segments) | full state replay ctrl |
|---|---|---|---|---|---|
| Taxi 2p | 46 [35–51] (5/10) | 56 [55–76] (10/10) | 63 [55–105] (10/10) | 100 [95–105] (10/10) | — (0/10) |
| Taxi 3p | 39 [36–41] (4/10) | 58 [55–81] (8/10) | 93 [55–106] (10/10) | 105 [100–106] (10/10) | — (0/10) |
| Office | 15 [15–20] (10/10) | 30 [30–30] (10/10) | 55 [50–55] (10/10) | 45 [35–50] (10/10) | 140 [110–180] (10/10) |
| Box World | 45 [35–70] (8/10) | 70 [50–115] (9/10) | 73 [55–125] (10/10) | 293 [110–410] (10/10), uncorrected | 320 [205–430] (9/10) |

Ours typically first reaches 0.9 within one evaluation after a replay warm start.

## Predictions

- **P1 (Taxi, D-FOCI).** 10/10 seeds reach 0.9 at every N, and the median steps to 0.9 is no
  higher than Ours (1d) at the same N, in both Taxi settings.
- **P2 (Taxi, full state).** 0/10 reach 0.9 at every N in both Taxi settings.
- **P3 (Office, D-FOCI).** 10/10 at every N; median steps to 0.9 ≤ 45K at every N, and within
  10K of Ours (1d) at N = 10K.
- **P4 (Office, full state).** Fewer seeds reach 0.9 than with D-FOCI at N = 10K, and its
  median steps to 0.9 (where reached) is higher than D-FOCI's at every N.
- **P5 (Box World, corrected D-FOCI).** At N = 100K, ≤ 5/10 seeds reach 0.9 (informed by the
  smoke test above); at N = 10K–50K, fewer seeds reach 0.9 than Ours (1d) at the same N.
- **P6 (Box World, full state).** ≤ 3/10 reach 0.9 at N = 10K and 25K (totals 140K and 200K,
  below the stored replay-control median of 320K).
- **P7 (Q-updates).** For every method and cell, in runs that reach 0.9 after their first
  segment, Q-updates to 0.9 are at least 5× the steps to 0.9.

## Report

Against Ours (each start: Empty + action, 1d, PDDL) at the same N: steps to first 0.9 and
Q-updates to first 0.9 (online plus replay, counted as in
`results/dynabs/fullstate_n/analysis/updates.md`), median [min–max], and runs reaching 0.9.
One figure per setting: steps to 0.9 against N, one line per method.

## Resources

About 1 GB per job (smoke test: 0.94 GB). While the Llama generation runs (model loaded,
about 20 GB free), 4 jobs in parallel keep free memory above 15 GB. Serial estimate about
2.5–3 h (corrected Box World D-FOCI about 2× the uncorrected spec's time), so about 45–60 min
at 4 jobs.

## Outcome (scored after the 250 runs; all exited 0)

Report: `results/dynabs/replay_control_n/analysis/report.md`, figure `steps_to_09.png/.pdf`,
per-run `runs.csv` (`scripts/dynabs_replay_control_n_report.py`).

- P1 held. Taxi D-FOCI 10/10 at every N; median steps to 0.9 26K/31K/56K (2p) and
  26K/36K/56K (3p) against Ours 1d 46K/56K/63K and 39K/58K/93K.
- P2 held. Taxi full state 0/10 at every N.
- P3 held. Office D-FOCI 10/10; 15K/30K/45K, equal to Ours 1d at 10K (15K).
- P4 held. Office full state 1/10, 9/10, 10/10 against D-FOCI's 10/10; medians 120K/111K/115K.
- P5 held (informed by the smoke test). Corrected Box World D-FOCI 0/10 at 10K, 25K and 50K and
  1/10 at 100K, against the uncorrected spec's 10/10 at 100K (best success median 0.80 against
  0.925; 6,256 against 1,345 Q-table keys at the end).
- P6 held. Box World full state 0/10 at 10K, 25K and 50K.
- P7 failed narrowly. 100 of the 101 runs that reached 0.9 after their first segment used at
  least 5× more Q-updates than steps; one (Office, full state, 10K, reached at 120K) used 3.5×.
