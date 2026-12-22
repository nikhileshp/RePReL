# Taxi: why strict zero-shot start states fail

Shares of all start states. Categories and causes are defined in reprel/rddl/failure_core.py. Rollouts end after 50 steps. Policies: highest mean training Q*.

| op | test set | method | success | unseen, moves optimal before | wrong move, then unseen | wrong moves only | success if unseen fixed | success if wrong moves fixed |
|---|---|---|---|---|---|---|---|---|
| pickup | walls_new_2p | D-FOCI | 0.464 | 0.500 | 0.036 | 0.000 | 0.952 | 0.464 |
| pickup | walls_new_2p | Ours | 0.607 | 0.357 | 0.036 | 0.000 | 0.952 | 0.607 |
| pickup | five_2p | D-FOCI | 0.039 | 0.961 | 0.000 | 0.000 | 1.000 | 0.039 |
| pickup | five_2p | Ours | 0.303 | 0.539 | 0.053 | 0.105 | 0.737 | 0.342 |
| pickup | four_open_3p | D-FOCI | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| pickup | four_open_3p | Ours | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| drop | walls_new_2p | D-FOCI | 0.464 | 0.500 | 0.036 | 0.000 | 0.952 | 0.464 |
| drop | walls_new_2p | Ours | 0.536 | 0.440 | 0.024 | 0.000 | 0.952 | 0.536 |
| drop | walls_new_2p | Ours, pruned | 0.607 | 0.357 | 0.036 | 0.000 | 0.952 | 0.607 |
| drop | five_2p | D-FOCI | 0.039 | 0.961 | 0.000 | 0.000 | 1.000 | 0.039 |
| drop | five_2p | Ours | 0.303 | 0.566 | 0.053 | 0.079 | 0.737 | 0.342 |
| drop | five_2p | Ours, pruned | 0.303 | 0.539 | 0.053 | 0.105 | 0.737 | 0.342 |
| drop | four_open_3p | D-FOCI | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| drop | four_open_3p | Ours | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| drop | four_open_3p | Ours, pruned | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |

## pickup, walls_new_2p, D-FOCI

- unseen novelty: new combination of seen values 0.536
- unseen differs from nearest training in: walls 0.399; taxi cell 0.137
- wrong cause: choice 0.036
- wrong ground difference: choice: same offset, walls differ at a diagonal cell next to the taxi 0.030; choice: same offset, walls differ two cells from the taxi 0.006

## pickup, walls_new_2p, Ours

- unseen novelty: new combination of seen values 0.393
- unseen differs from nearest training in: walls 0.315; direction 0.042; capped gap 0.036
- wrong cause: choice 0.036
- wrong ground difference: choice: same offset, walls differ at a diagonal cell next to the taxi 0.030; choice: same offset, walls differ two cells from the taxi 0.006

## pickup, five_2p, D-FOCI

- unseen novelty: new value: target cell 0.474; new value: taxi cell, target cell 0.276; new combination of seen values 0.118; new value: taxi cell 0.092
- unseen differs from nearest training in: taxi cell, target cell 0.434; target cell, walls 0.197; taxi cell 0.145; target cell 0.118; walls 0.066

## pickup, five_2p, Ours

- unseen novelty: new combination of seen values 0.592
- unseen differs from nearest training in: walls 0.526; direction 0.039; capped gap 0.026
- wrong cause: merged 0.118; choice 0.039
- wrong ground difference: merged: offset to the target not in training (beyond the capped gap) 0.105; choice: offset to the target not in training (beyond the capped gap) 0.039; merged: same offset, walls differ at a diagonal cell next to the taxi 0.013

Merged states, 8 failing starts. Same abstract state {'direction': '(-1, -1)', 'capped gap': '(1, 2)', 'walls': '(True, True, False, True)'}; the table moves ('move', (-1, 0)), the test state needs ('move', (1, 0)). Difference: offset to the target not in training (beyond the capped gap).

```
test:
P.#..
..#T.
.....
.##..
.##..

training:
P...
##T.
....
....
```

Merged states, 1 failing starts. Same abstract state {'direction': '(1, 1)', 'capped gap': '(1, 2)', 'walls': '(True, True, False, False)'}; the table moves ('move', (1, 0)), the test state needs ('move', (-1, 0)). Difference: same offset, walls differ at a diagonal cell next to the taxi.

```
test:
..#..
..#..
.....
T##..
.##P.

training:
....
....
T#.#
...P
```

## drop, walls_new_2p, D-FOCI

- unseen novelty: new combination of seen values 0.536
- unseen differs from nearest training in: taxi cell 0.280; walls 0.256
- wrong cause: choice 0.036
- wrong ground difference: choice: same offset, walls differ at a diagonal cell next to the taxi 0.030; choice: same offset, walls differ two cells from the taxi 0.006

## drop, walls_new_2p, Ours

- unseen novelty: new combination of seen values 0.464
- unseen differs from nearest training in: walls 0.167; straight_clear 0.161; capped gap 0.095; walls, straight_clear 0.030; direction 0.006; direction, straight_clear 0.006
- wrong cause: choice 0.024
- wrong ground difference: choice: same offset, walls differ at a diagonal cell next to the taxi 0.018; choice: same offset, walls differ two cells from the taxi 0.006

## drop, walls_new_2p, Ours, pruned

- unseen novelty: new combination of seen values 0.393
- unseen differs from nearest training in: walls 0.310; capped gap 0.054; direction 0.030
- wrong cause: choice 0.036
- wrong ground difference: choice: same offset, walls differ at a diagonal cell next to the taxi 0.030; choice: same offset, walls differ two cells from the taxi 0.006

## drop, five_2p, D-FOCI

- unseen novelty: new value: target cell 0.474; new value: taxi cell, target cell 0.276; new combination of seen values 0.118; new value: taxi cell 0.092
- unseen differs from nearest training in: taxi cell, target cell 0.474; target cell, walls 0.158; taxi cell 0.132; target cell 0.118; walls 0.079

## drop, five_2p, Ours

- unseen novelty: new combination of seen values 0.618
- unseen differs from nearest training in: walls 0.289; straight_clear 0.132; capped gap 0.105; direction 0.066; walls, straight_clear 0.026
- wrong cause: merged 0.092; choice 0.039
- wrong ground difference: merged: offset to the target not in training (beyond the capped gap) 0.079; choice: offset to the target not in training (beyond the capped gap) 0.039; merged: same offset, walls differ at a diagonal cell next to the taxi 0.013

Merged states, 6 failing starts. Same abstract state {'direction': '(-1, -1)', 'capped gap': '(1, 2)', 'walls': '(True, True, False, True)', 'straight_clear': '(False, True)'}; the table moves ('move', (-1, 0)), the test state needs ('move', (1, 0)). Difference: offset to the target not in training (beyond the capped gap).

```
test:
P.#..
..#T.
.....
.##..
.##..

training:
P...
##T.
....
....
```

Merged states, 1 failing starts. Same abstract state {'direction': '(1, 1)', 'capped gap': '(1, 2)', 'walls': '(True, True, False, False)', 'straight_clear': '(False, True)'}; the table moves ('move', (1, 0)), the test state needs ('move', (-1, 0)). Difference: same offset, walls differ at a diagonal cell next to the taxi.

```
test:
..#..
..#..
.....
T##..
.##P.

training:
....
....
T#.#
...P
```

## drop, five_2p, Ours, pruned

- unseen novelty: new combination of seen values 0.592
- unseen differs from nearest training in: walls 0.447; capped gap 0.105; direction 0.039
- wrong cause: merged 0.118; choice 0.039
- wrong ground difference: merged: offset to the target not in training (beyond the capped gap) 0.105; choice: offset to the target not in training (beyond the capped gap) 0.039; merged: same offset, walls differ at a diagonal cell next to the taxi 0.013

Merged states, 8 failing starts. Same abstract state {'direction': '(-1, -1)', 'capped gap': '(1, 2)', 'walls': '(True, True, False, True)'}; the table moves ('move', (-1, 0)), the test state needs ('move', (1, 0)). Difference: offset to the target not in training (beyond the capped gap).

```
test:
P.#..
..#T.
.....
.##..
.##..

training:
P...
##T.
....
....
```

Merged states, 1 failing starts. Same abstract state {'direction': '(1, 1)', 'capped gap': '(1, 2)', 'walls': '(True, True, False, False)'}; the table moves ('move', (1, 0)), the test state needs ('move', (-1, 0)). Difference: same offset, walls differ at a diagonal cell next to the taxi.

```
test:
..#..
..#..
.....
T##..
.##P.

training:
....
....
T#.#
...P
```
