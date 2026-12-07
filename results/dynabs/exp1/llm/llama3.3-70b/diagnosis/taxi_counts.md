# Taxi counts per setting (1b, 1g) and why 1d left spurious edges

Medians over seeds; round 0, both operators summed, unless said. See the script's docstring for every definition.

## 1b

| setting | runs | distinct (ground state, action) | mismatch pairs at the start of round 0: one suspect / several / mixed / other-object | the same after round 0 | abstract-state-action pairs needing an other-object variable (after round 0; at the start) | edges added | rounds | success |
|---|---|---|---|---|---|---|---|---|
| taxi_p1 | 10 | 5,156 | 816 / 7,006 / 0 / 0 | 0 / 0 / 0 / 0 | 0; 0 | 10 | 2 | 1 |
| taxi_p2 | 10 | 21,633 | 2,096 / 9,462 / 136,440 / 40 | 0 / 0 / 78 / 40 | 10; 2 | 10 | 2 | 0.90 |
| taxi_p3 | 10 | 26,168 | 2,056 / 2,906 / 217,650 / 46 | 0 / 0 / 93 / 46 | 9.50; 2 | 10 | 2 | 0.77 |

## 1g

| setting | runs | distinct (ground state, action) | mismatch pairs at the start of round 0: one suspect / several / mixed / other-object | the same after round 0 | abstract-state-action pairs needing an other-object variable (after round 0; at the start) | edges added | rounds | success |
|---|---|---|---|---|---|---|---|---|
| taxi_p1 | 10 | 5,156 | 816 / 7,006 / 0 / 0 | 0 / 0 / 0 / 0 | 0; 0 | 13 | 2 | 1 |
| taxi_p2 | 10 | 21,633 | 2,096 / 9,462 / 136,440 / 40 | 0 / 0 / 78 / 40 | 10; 2 | 13 | 2 | 0.90 |
| taxi_p3 | 10 | 26,168 | 2,056 / 2,906 / 217,650 / 46 | 0 / 0 / 93 / 46 | 9.50; 2 | 13 | 2 | 0.77 |

## 1d: why each spurious edge left from the start stayed (totals)

| setting | spurious edges | not tried | counted as supported | test failed |
|---|---|---|---|---|
| taxi_p1 | 42 | 42 | 0 | 0 |
| taxi_p2 | 46 | 46 | 0 | 0 |
| taxi_p3 | 46 | 46 | 0 | 0 |

Edges, by operator and reason (all settings):

- drop: delivered(P) -> delivered(P): not tried (30)
- drop: in(P,taxi) -> delivered(P): not tried (30)
- drop: in(P,taxi) -> in(P,taxi): not tried (30)
- pickup: delivered(P) -> delivered(P): not tried (26)
- pickup: dest(P,Location) -> delivered(P): not tried (18)
