# D-FOCI sample budget, Taxi (fitted schedule per budget, 5k-step evaluations)

## Finding: the loop's final policy is D-FOCI's policy (same seed)

In 20 of 20 runs compared, the loop's stored fitted final training (`results/dynabs/exp1/sweep/steps_100000/fitted/<1b|1g>_taxi_p<2|3>_<3000-3004>.json`) has the same evaluation history as D-FOCI trained for 100,000 steps with the same seed (`results/dynabs/dfoci_budget/fitted/dfoci_taxi_p<p>_b100000_<seed>.json`): every evaluation's steps, episodes, success and return are equal. The loop's final abstraction partitions states as D-FOCI does (README 3m.4), and the final training uses the same seeds `[seed, 1000]`, so the two learners see the same trajectories and learn the same policy. A same-seed per-start-state comparison (loop vs D-FOCI) therefore cannot differ and was not run. For the other Llama runs (1b-1d, 10 seeds) the identity is inferred from their partition (90 of 90 same as D-FOCI), not measured.

### Runs compared

- 1b p2 3000: identical
- 1b p2 3001: identical
- 1b p2 3002: identical
- 1b p2 3003: identical
- 1b p2 3004: identical
- 1b p3 3000: identical
- 1b p3 3001: identical
- 1b p3 3002: identical
- 1b p3 3003: identical
- 1b p3 3004: identical
- 1g p2 3000: identical
- 1g p2 3001: identical
- 1g p2 3002: identical
- 1g p2 3003: identical
- 1g p2 3004: identical
- 1g p3 3000: identical
- 1g p3 3001: identical
- 1g p3 3002: identical
- 1g p3 3003: identical
- 1g p3 3004: identical

## Ratio loop / D-FOCI (same success), median (min-max) per condition

| condition | passengers | runs | loop total steps, median | ratio median (min-max) | no D-FOCI budget reaches it |
|---|---|---|---|---|---|
| 1b | 2 | 10 | 300,616 | 3.005 (3.0-4.01) | 0 |
| 1b | 3 | 10 | 300,234 | 3.005 (3.0-4.01) | 0 |
| 1c | 2 | 10 | 300,616 | 3.005 (3.0-4.01) | 0 |
| 1c | 3 | 10 | 300,234 | 3.005 (3.0-4.01) | 0 |
| 1d | 2 | 10 | 300,616 | 3.005 (3.0-4.01) | 0 |
| 1d | 3 | 10 | 300,234 | 3.005 (3.0-4.01) | 0 |
| 1g | 2 | 10 | 300,616 | 3.005 (3.0-4.01) | 0 |
| 1g | 3 | 10 | 300,234 | 3.005 (3.0-4.01) | 0 |
