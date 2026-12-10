# `full_state` off, trained: questions, settings and predictions (written before the runs)

Date: 2026-12-10. Branch `feature/data-driven-check`. Background: the replay
(`results/dynabs/fullstate_replay/`, `scripts/dynabs_fullstate_replay.py`) re-ran refinement on
the stored logs of the current-protocol runs with `full_state` off. Round 0 is exact there;
later rounds reused logs the `full_state`-on runs collected. These runs train for real, so each
mode collects its own logs.

## Questions

1. **Edges.** Do trained `full_state`-off runs end with the edges the replay predicts (Office
   `pickup` gains the true `at(X,Location)` -> reward / terminated; Taxi p2/p3 `pickup` gains the
   spurious `dest(P,Location)` -> reward / terminated; Box World about twice the in-scope edges)?
2. **Data collected.** Does the rule change the data the loop collects? Round 0 should not
   change (same seed, same start DBN, same learner). From round 1 the learner trains on another
   abstraction, so its policy, and with it where exploration and exploitation take the agent,
   can change. Measured per round and operator: steps, episodes, rows, distinct ground states,
   distinct abstract states under each mode's DBN, the overlap of visited ground states
   (Jaccard) and the Jensen-Shannon divergence of the visit distributions, and the exploration
   schedule actually used (the epsilon at the start and end of the round).
3. **Success.** Final-training success (and success against training steps) with `full_state`
   on vs off, per setting, start and N.
4. **N.** How do 1-3 change with the steps per round N?

## Settings

- `full_state` on and off (new flag `--full-state on|off` of `scripts/dynabs_exp1.py`; default
  on, so earlier commands are unchanged).
- N (steps per round) = 10,000, 25,000, 50,000, 100,000. Final training 100,000 steps in every
  run (as the N sweep), domain schedule.
- Offline warm start in every round and in the final training (`--warm-start offline
  --final-schedule domain`), the Table 2 protocol otherwise (Box World: `--tie-break coarsest
  --patience 3 --round-limit 10`).
- Starts: Empty + action (`1g+action`), Ours (`1d`; Taxi `llama3.3-70b`, Office and Box World
  `llama3.3-70b-rewardparent`, as Table 2), PDDL (`1p`).
- Settings: Taxi p2, Taxi p3, Office (fixed items), Office (random items,
  `DYNABS_OFFICE=random_items`), Box World. Seeds 3000-3009.
- Runs: off 4 N x 3 starts x 5 settings x 10 seeds = 600. On at N = 10K, 25K, 50K: 450. On at
  100K exists (`exp1/warm_c`, `empty_action`, `pddl_start`, `office_random`) except PDDL on
  random-items Office: 10. Total 1,060 new runs.
- Output: `results/dynabs/fullstate_n/{on,off}/steps_<N>/` and, for random-items Office,
  `results/dynabs/fullstate_n/{on,off}/steps_<N>_random_office/`.
- 16 jobs at once on 32 cores, `OMP_NUM_THREADS=1`, `nice`. Jobs list in
  `results/dynabs/fullstate_n/jobs.txt`. No LLM call (stored starts).

## Predictions

P1. Round 0's rows are identical between on and off for the same (setting, start, seed, N), in
every pair. Round 0's DBN decision under off equals the replay's.

P2. Edges at the end (all N): Office `pickup` with off has `at(X,Location)` -> reward in at least
9/10 runs of every start; with on in at most 1/10 for Empty + action. Taxi p2/p3 `pickup` with off
has `dest(P,Location)` -> reward in at least 7/10 runs per start at N >= 25K; with on in 0/10.
Box World: off ends with at least 1.5 times the in-scope edges of on, at every N. Taxi drop and
Office deliver: the same edges in both modes in at least 9/10 runs.

P3. Data: from round 1, logs differ between modes in every setting where some operator's DBN
differs after round 0 (expected: all five settings). Distinct ground states per round within 20%
between modes; the epsilon schedule identical (it depends on episodes, not on the DBN) except
through the episode count.

P4. Success (final training, last evaluation, mean over 10 seeds):
- Office, Empty + action: off higher than on by at least 0.1 at every N (on keeps only
  `at(agent,Location)` for reward). Office Ours / PDDL: within 0.05.
- Taxi p2/p3: off within 0.05 of on at N = 100K; at N = 10K off lower (larger phi) or equal.
- Box World: off lower than on at every N; at least 0.1 lower at N = 10K and 25K (abstract
  states close to ground states learn slower).

P5. N: the on/off edge gap in Box World grows with N (more pairs, more single differences);
success of both modes rises with N.

What would contradict the reading so far: Taxi off without `dest` edges (P2), Box World off with
success equal to or above on (P4), round-0 rows that differ (P1, a determinism bug).
