# Taxi with fuel: first result (Dec 31)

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
