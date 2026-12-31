# Taxi with fuel: first result (Dec 31)

**Current numbers (Dec 31, pick rule of `../main/PLAN.md`: no loop or failure from the training states in which a
plan begins the operator, then validation, then fewest abstract states; a run without such a candidate counts as 0).**
The tables further down use the earlier rule (validation only) and are kept as a record.

| Zero-shot, mean of 5 runs | 10x10 | 12x12 | 10x10, 8 places | 20x20, 4 passengers |
|---|---|---|---|---|
| Ours, 3 rounds, corrected prompt | 0 | 0 | 0 | 0 |
| Ours, 3 rounds, old prompt | 0 | 0 | 0 | 0 |
| Ours, 6 rounds for drop, old prompt | .60 | .60 | .60 | .60 |
| greedy D2L with slack, tolerance 0 (no loop check, as in the other domains) | .94 | .89 | .93 | .81 |

- 3 rounds: no drop candidate passes in any run, with either prompt. Pickup passes in 5 of 5 runs (corrected) and 4 of 5 (old).
- 6 rounds: runs 0, 1 and 3 have a passing candidate for both operators and finish every task; runs 2 and 4 count as 0.
- `pick_no_loops.py`, `test_no_loops.py`, `no_loops.json`, `ours/test_*_no_loops.json`.

Zero-shot success on the whole task within the normal step limit, on new maps with other tanks: 32 maps per
size, 3 starts, 5 seeds for random ties. Candidates are picked on the 8x8 validation maps.

| method | 10x10 | 12x12 | 10x10, 8 places | 20x20, 4 passengers |
|---|---|---|---|---|
| Ours, mean of 5 runs | .37 | .49 | .54 | .18 |
| Ours, runs 0 to 4 | .50 .50 .08 .50 .25 | .66 .66 .09 .66 .38 | .66 .66 .34 .66 .39 | .25 .25 .01 .25 .12 |
| greedy D2L with slack, tolerance 0 | .94 | .89 | .93 | .81 |

- 31 LLM calls (30 plus one repeat of an unusable answer), 120 candidates. None crashes on the training data.
- `pickup`: 10 candidates in 3 of 5 runs are safe. On the validation maps the pick reaches 1.00 in 4 runs, .58 in one.
- `drop`: no candidate of 60 is safe, the best reaches .61 on the validation maps. In `pickup`, 37 of 60
  candidates in 4 runs ask whether the fuel covers the drive to the passenger and then to the station. In
  `drop` none asks this for the destination: they check the drive to the destination alone.
- Greedy D2L with slack is our own variant, not the published D2L. The version fixed for the other domains
  has tolerance .01; here it selects no feature for `drop`, so it cannot do the task. Tolerance 0 is better on the validation
  maps of this domain (`pickup` .95, `drop` .97) and was tested because of that, before its test scores
  were seen. D2L without slack (greedy and solver) solves no task on 8x8, 10x10 and 12x12 (development maps).

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 WITH=taxifuel
    python results/studies/taxi_fuel/validate_ours.py
    python results/studies/taxi_fuel/test_ours.py "10x10 fresh" 4
    D2L_TOL=0 python -m reprel.rddl.d2l_greedy_slack fresh taxifuel 4

## Why drop fails (no LLM calls)

- One missing check. `repair_drop.py` changes only the calls of `enough` in the 60 drop candidates, so that
  each also asks for the drive from the destination to the station. Then 21 candidates are safe on the
  training data (before: 0), and 49 reach 1.00 on the validation maps (before: best .61).
- The counterexamples do not make this check easy to find (`counterexample_distances.py`). In 10 of the 20
  pairs shown for drop, the two states differ in this check and not in the fuel for the destination alone.
  In none of the 10 can all distances be worked out from the cells shown. The pairs for pickup have the
  same gap (6 of 17, 0 of 6), so this alone does not explain why pickup succeeds.
- In pickup, 2 of 5 runs use the check in round 1, before any feedback. In drop no run does.

## Rounds 4 to 6 for drop (15 more calls, same prompt and feedback)

| Ours | 10x10 | 12x12 | 10x10, 8 places | 20x20, 4 passengers |
|---|---|---|---|---|
| mean of 5 runs | .75 | .81 | .81 | .67 |
| runs 0 to 4 | 1.00 1.00 .50 1.00 .25 | 1.00 1.00 .66 1.00 .38 | 1.00 1.00 .66 1.00 .39 | 1.00 1.00 .25 1.00 .12 |

- drop is picked from rounds 1 to 6, pickup from rounds 1 to 3, both on the 8x8 validation maps.
- 3 of 5 runs write the missing check (runs 0, 1, 3 in rounds 4, 6, 5) and reach 1.00 on the validation maps.
  3 of the 60 new candidates are safe, all in run 0, round 4.
- Runs 0 and 3 lose the check again in the next round; the pick is over all rounds.
- Scripts: `run_drop_rounds.sh`, `validate_rounds4to6.py`, `test_rounds4to6.py`.

## Corrected prompt (30 calls, pickup and drop, 3 rounds): the main runs from here on

The prompt said "The task is lost as soon as the fuel is not enough to drive to the station", not that the
subtask fails then. Corrected to "The subtask fails as soon as ...", after the results above were seen.

| Ours, 3 rounds | 10x10 | 12x12 | 10x10, 8 places | 20x20, 4 passengers |
|---|---|---|---|---|
| old sentence | .37 | .49 | .54 | .18 |
| corrected sentence | .26 | .32 | .44 | .12 |
| runs 0 to 4, corrected | .50 .50 .08 .00 .24 | .66 .66 .09 .00 .21 | .66 .66 .34 .00 .54 | .25 .25 .01 .00 .07 |

- None of the 60 drop candidates checks the drive from the destination to the station; none is safe. The
  best reaches .67 on the validation maps. Pickup: 1.00 in all 5 runs, 12 safe candidates.
- The wording did not cause the failure. Five runs a side do not show that it made things worse.
- Rounds 4 to 6 above belong to the old sentence.
- Scores: `SET=fixed_prompt` with `validate_ours.py` and `test_ours.py`, folder `fixed_prompt_scores/`.
