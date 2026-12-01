# Taxi learning runs under the two subtask options

Plan step C3. `reprel_dfoci` on the `eight` layout with the settings of `results/taxi/README.md`
(alpha 0.1, gamma 0.99, epsilon 0.75 to 0.01 over 2000 episodes, evaluation every 20k steps
with 20 episodes, 5 seeds, 1.5M steps), changing only the subtask options:

| experiment | passengers | subtask reward | fail on precondition break | terminal reward |
|---|---|---|---|---|
| baseline (`results/taxi/`) | 2, 3 | environment | no | 10 |
| `taxi_p3_env_tr11` (added later) | 3 | environment | no | 11 |
| `taxi_p2_fail`, `taxi_p3_fail` | 2, 3 | environment | yes (failure pays -11) | 11 |
| `taxi_p2_intrinsic` | 2 | intrinsic (step cost -0.1) | no | 10 |
| `taxi_p2_both`, `taxi_p3_both` | 2, 3 | intrinsic | yes | 11 |

Commands: `bash scripts/run_taxi_semantics.sh 5`, then
`uv run python scripts/summarise_taxi_semantics.py --failures`. Per-seed curves are in
`metrics/`; each run folder under `outputs/` also has `logs/run-*.log`.

## Results

| experiment | steps to 90% success (median) | final success | final return | dips after convergence, per seed | subtask failures per evaluation episode |
|---|---|---|---|---|---|
| baseline, 2 passengers | 80k | 1.00 | 55.7 +/- 0.1 | 0, 0, 0, 1, 1 | not applicable |
| `taxi_p2_fail` | 100k | 1.00 | 55.6 +/- 0.1 | 0, 0, 0, 0, 0 | 0.000 |
| `taxi_p2_intrinsic` | 120k | 1.00 | 55.6 +/- 0.1 | 0, 0, 0, 0, 0 | 0.000 |
| `taxi_p2_both` | 100k | 1.00 | 55.7 +/- 0.2 | 0, 0, 0, 0, 0 | 0.000 |
| baseline, 3 passengers | 120k | 1.00 | 81.3 +/- 4.1 | 7, 5, 2, 5, 6 | not applicable |
| `taxi_p3_env_tr11` (baseline subtask, terminal reward 11) | 120k | 1.00 | 83.5 +/- 0.1 | 4, 2, 3, 3, 6 | not applicable |
| `taxi_p3_fail` | 100k | 1.00 | 83.4 +/- 0.1 | 0, 0, 0, 0, 0 | 0.000 |
| `taxi_p3_both` | 120k | 1.00 | 83.5 +/- 0.2 | 0, 0, 0, 0, 0 | 0.000 |

A dip is an evaluation with success below 0.9 after the first evaluation at or above 0.9.
Failures per episode were measured afterwards by loading the saved agents and running 50
greedy evaluation episodes per seed.

## What the numbers say

1. **The dips after convergence disappear.** The baseline with three passengers has 2 to 7
   dips per seed (25 in total); every run with failure termination has none, with either
   reward. With two passengers the baseline has 2 dips in total and the new runs none.
2. **Final quality is unchanged.** Success is 1.00 everywhere. The baseline's lower final
   return with three passengers (81.3 +/- 4.1) is one seed whose last evaluation was a dip
   (73.0; the other four are 83.1 to 83.5). The baseline rerun with terminal reward 11 ends
   at 83.5 +/- 0.1, the same as with failure termination (83.4 +/- 0.1). An earlier version
   of this file read the difference as a small gain; it is not one.
3. **Speed of learning is about the same.** Steps to 90% success move by one evaluation
   interval in either direction (evaluations are 20k steps apart), so no difference can be
   claimed.
4. **Once trained, the agents never trigger a failure**: 0 subtask failures in 250 evaluation
   episodes per experiment. The failure termination shapes what is learned; it is not used at
   test time.

## What this does and does not show

- It is consistent with the exact check (`results/taxi_ground/README.md`): under the default
  subtask, boarding the wrong passenger is an optimal action for the subtask, so the learner
  has a reason to drift towards it; with failure termination it is not.
- It does not separate the two options at three passengers: there is no run with the
  intrinsic reward alone and three passengers. At two passengers the intrinsic reward alone
  also gives no dips, but the baseline has only two there, so that comparison is weak.
- The baseline in `results/taxi/` was run earlier, at commit `bdb71a6` or before, with
  terminal reward 10. `taxi_p3_env_tr11` repeats it with terminal reward 11 (same subtask
  otherwise: environment reward, no failure termination), so that it differs from
  `taxi_p3_fail` in failure termination only. It has 18 dips over the five seeds (4, 2, 3,
  3, 6) against 25 with terminal reward 10 and 0 with failure termination. The terminal
  reward is therefore not what removes the dips. Whether 18 against 25 is a real effect of
  the terminal reward cannot be said from five seeds.
- Five seeds; the dip counts are totals, with no test of significance.
- The environment return (the quantity plotted) is the same quantity as in the baseline; the
  learner-side reward differs between rows by construction.
