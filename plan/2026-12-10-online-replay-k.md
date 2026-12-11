# Per-step replay: Ours against spread D-FOCI and spread full state (main batch)

Written 2026-12-10, before any main-batch run. Pilot (Taxi 2p, N = 25K, 3 seeds, k in 4/16/64):
`results/dynabs/online_pilot/analysis/report.md` (commit c000b5b). Chosen k = 64 (the smallest k
whose D-FOCI median steps to 0.9 is within 10% of the best; k = 16 was 41% slower).

## Runs (not launched until approved)

`results/dynabs/online_k64/`, jobs from `scripts/dynabs_online_k_jobs.py --k 64` (640):
- Ours, LLM start (1d) and PDDL start (1p): each old run's exact command (full_state on; 100K:
  the stored runs), plus `--step-replay 64 --epsilon-schedule global`. Stored Llama generations,
  no LLM call. Evaluation every 5,000 steps (the domain's, as the old runs).
- D-FOCI spread (Box World: the RePReL rule) and full-state spread, fixed k = 64, over the old
  Ours (LLM start) run's online steps.
- Taxi 2p, Taxi 3p, Office, Box World x N 10K, 25K, 50K, 100K x seeds 3000-3009.

Steps to 0.9: the first evaluation with success >= 0.9 (Ours: curves chained over the iterations
and the final training). "Old" = the burst-replay run of the same start, setting, N and seed.

## Predictions and how each is scored

1. **Ours (LLM start) is faster than its old burst run.** Per (setting, N) cell: steps to 0.9
   lower than the old run's in >= 8 of the seeds where both reach 0.9 (a seed reaching 0.9 only
   in the new run counts as faster). Held if it holds in >= 14 of the 16 cells.
2. **Ours (PDDL start) matches D-FOCI spread in Taxi and Office.** Per seed |steps to 0.9 (1p) -
   steps to 0.9 (D-FOCI spread)| <= 10K, in >= 8/10 seeds per cell, in >= 10 of the 12 Taxi and
   Office cells. (The PDDL start's phi groups the decision states as D-FOCI does, Part B.)
3. **D-FOCI spread does not depend on N in Taxi and Office** (N only changes its online budget):
   median steps to 0.9 within 5K of each other across the four N, per setting. Held in all three.
4. **The LLM-start gap to D-FOCI grows with N** (iteration 0 cannot succeed without the location
   variables, pilot): median (Ours 1d - D-FOCI spread) steps to 0.9 increases from 10K to 100K
   in Taxi 2p, Taxi 3p and Office (non-decreasing over the four N). Held in >= 2 of 3.
5. **Box World: D-FOCI (RePReL) spread beats full-state spread** at each N (more seeds reach 0.9,
   or at equal counts a lower median). Held at >= 3 of 4 N. Disclosure: the Part D interim
   (spread at Ours' update rate, 100K and part of 50K) already showed this direction.
6. **Big jumps follow phi changes.** Over all Ours runs with jumps >= 0.3 between consecutive
   evaluations: class (b) (a rebuild with no phi change) is <= 10% of the jumps, and class (a)
   (right after a phi change) is the largest class in Taxi and Office.
7. **Refinement ends where it did.** Ours' final phi equals its old run's final phi (every
   operator's kept set) in >= 80% of runs per setting and start. Box World is the most likely
   to fail (its refinement is the least stable in the old runs).

Report (per setting x N): runs reaching 0.9 out of 10, median steps to 0.9, total updates by
type (online / per-step replay / rebuild), iterations and stop reasons for Ours, and whether
Ours' final phi equals its old run's. Each prediction is marked held or failed as scored above.

## Added before launch (2026-12-10, user): pddl_frozen

`pddl_frozen`: PDDL start, refinement off (`--refine off`: the starting DBNs are kept; iterations,
rebuilds and the stop at `patience` iterations without change run as usual), k = 64, global
epsilon. All four settings, N = 25K and 100K, seeds 3000-3009 (80 runs), in
`results/dynabs/online_k64/pddl_frozen/`.

8. **Freezing the PDDL abstraction costs nothing in Taxi and Office, and hurts in Box World.**
   Taxi 2p, Taxi 3p, Office: per seed |steps to 0.9 (frozen) - steps to 0.9 (Ours, PDDL
   start)| <= 10K in >= 8/10 seeds, at both N (6 cells; held if >= 5). (Part B: the PDDL start's
   phi already groups the decision states as D-FOCI does, and refinement only drops variables
   constant within a subtask.) Box World: frozen reaches 0.9 in fewer seeds, or at equal counts
   later (higher median), than Ours (PDDL start), at both N (held if at both).

Queue order (user): (a) every kind at N = 25K, all settings; (b) Box World, every N; (c) N = 100K;
(d) N = 10K and 50K. Partial summary of whatever has finished at about 07:00.

## Added before launch (2026-12-10, user): dfoci_pos

`dfoci_pos`: an expert-style abstraction for our Box World with positions instead of sensors
(`reprel/dfoci/boxworld_pos.yaml`): pick_key(K) keeps at(agent,Loc), at(K,Loc), own(K); unlock(L)
keeps at(agent,Loc), at(L,Loc), open(L) (the needed key is owned throughout unlock's scope, its
precondition, so it is left out). Same k = 64 spread training as the D-FOCI spread runs; Box
World, N = 25K and 100K, seeds 3000-3009 (20 runs), in `results/dynabs/online_k64/spread/`
(kind `dfoci_pos_spread`). Runs after the main batch, before the generation blocks, once the user
has seen the phi definition.

9. **Positions are enough.** At each N, the median steps to 0.9 of dfoci_pos is within N of
   Ours' median, for both starts (LLM start (reward-parent) and PDDL start, this batch). Held if
   all four comparisons hold; a kind reaching 0.9 in fewer than half the seeds fails its cell.
