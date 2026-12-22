# Taxi: why strict zero-shot start states fail

Shares of all start states. Categories and causes are defined in reprel/rddl/failure_core.py. Rollouts end after 50 steps. Policy: the abstract action with the highest mean training Q* among those that exist in the state.

| op | test set | method | success | unseen, moves optimal before | wrong move, then unseen | wrong moves only | success if unseen fixed | success if wrong moves fixed |
|---|---|---|---|---|---|---|---|---|
| pickup | walls_new_2p | D-FOCI | 0.464 | 0.500 | 0.036 | 0.000 | 0.952 | 0.464 |
| pickup | walls_new_2p | Ours | 0.607 | 0.357 | 0.036 | 0.000 | 0.952 | 0.607 |
| pickup | five_2p | D-FOCI | 0.039 | 0.961 | 0.000 | 0.000 | 1.000 | 0.039 |
| pickup | five_2p | Ours | 0.303 | 0.539 | 0.053 | 0.105 | 0.737 | 0.342 |
| pickup | four_open_3p | D-FOCI | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| pickup | four_open_3p | Ours | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| pickup | six_open_2p | D-FOCI | 0.062 | 0.938 | 0.000 | 0.000 | 1.000 | 0.062 |
| pickup | six_open_2p | Ours | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| pickup | six_walls_2p | D-FOCI | 0.033 | 0.967 | 0.000 | 0.000 | 1.000 | 0.033 |
| pickup | six_walls_2p | Ours | 0.250 | 0.717 | 0.033 | 0.000 | 0.825 | 0.267 |
| drop | walls_new_2p | D-FOCI | 0.464 | 0.500 | 0.036 | 0.000 | 0.952 | 0.464 |
| drop | walls_new_2p | Ours | 0.536 | 0.440 | 0.024 | 0.000 | 0.952 | 0.536 |
| drop | walls_new_2p | Ours, pruned | 0.607 | 0.357 | 0.036 | 0.000 | 0.952 | 0.607 |
| drop | five_2p | D-FOCI | 0.039 | 0.961 | 0.000 | 0.000 | 1.000 | 0.039 |
| drop | five_2p | Ours | 0.303 | 0.566 | 0.053 | 0.079 | 0.737 | 0.342 |
| drop | five_2p | Ours, pruned | 0.303 | 0.539 | 0.053 | 0.105 | 0.737 | 0.342 |
| drop | four_open_3p | D-FOCI | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| drop | four_open_3p | Ours | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| drop | four_open_3p | Ours, pruned | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| drop | six_open_2p | D-FOCI | 0.062 | 0.938 | 0.000 | 0.000 | 1.000 | 0.062 |
| drop | six_open_2p | Ours | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| drop | six_open_2p | Ours, pruned | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| drop | six_walls_2p | D-FOCI | 0.033 | 0.967 | 0.000 | 0.000 | 1.000 | 0.033 |
| drop | six_walls_2p | Ours | 0.250 | 0.733 | 0.000 | 0.017 | 0.975 | 0.250 |
| drop | six_walls_2p | Ours, pruned | 0.250 | 0.717 | 0.033 | 0.000 | 0.825 | 0.267 |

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

## pickup, six_open_2p, D-FOCI

- unseen novelty: new value: taxi cell, target cell 0.417; new value: target cell 0.333; new value: taxi cell 0.139; new combination of seen values 0.049
- unseen differs from nearest training in: taxi cell, target cell 0.562; target cell 0.188; taxi cell 0.188

## pickup, six_walls_2p, D-FOCI

- unseen novelty: new value: taxi cell, target cell 0.400; new value: target cell 0.350; new value: taxi cell 0.133; new combination of seen values 0.083
- unseen differs from nearest training in: taxi cell, target cell 0.550; taxi cell 0.192; target cell 0.125; target cell, walls 0.075; walls 0.025

## pickup, six_walls_2p, Ours

- unseen novelty: new combination of seen values 0.750
- unseen differs from nearest training in: walls 0.600; direction 0.100; capped gap 0.050
- wrong cause: merged 0.033
- wrong ground difference: merged: offset to the target not in training (beyond the capped gap) 0.033

Merged states, 2 failing starts. Same abstract state {'direction': '(1, -1)', 'capped gap': '(2, 2)', 'walls': '(False, True, True, True)'}; the table moves ('move', (1, 0)), the test state needs ('move', (0, -1)). Difference: offset to the target not in training (beyond the capped gap).

```
test:
......
..#...
..#.#.
..T.#.
.#....
P.#...

training:
..T.
....
....
P...
```

Merged states, 1 failing starts. Same abstract state {'direction': '(1, 1)', 'capped gap': '(1, 2)', 'walls': '(True, True, False, False)'}; the table moves ('move', (1, 0)), the test state needs ('move', (-1, 0)). Difference: offset to the target not in training (beyond the capped gap).

```
test:
......
..#...
..#.#.
....#.
T#....
..#..P

training:
....
....
T#.#
...P
```

Merged states, 1 failing starts. Same abstract state {'direction': '(0, 1)', 'capped gap': '(0, 2)', 'walls': '(True, False, False, True)'}; the table moves ('move', (0, 1)), the test state needs ('move', (-1, 0)). Difference: offset to the target not in training (beyond the capped gap).

```
test:
......
..#...
..#.#.
....#.
.#....
T.#..P

training:
....
....
.#.#
T..P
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

## drop, six_open_2p, D-FOCI

- unseen novelty: new value: taxi cell, target cell 0.417; new value: target cell 0.333; new value: taxi cell 0.139; new combination of seen values 0.049
- unseen differs from nearest training in: taxi cell, target cell 0.417; target cell 0.188; target cell, walls 0.146; taxi cell 0.139; walls 0.049

## drop, six_walls_2p, D-FOCI

- unseen novelty: new value: taxi cell, target cell 0.400; new value: target cell 0.350; new value: taxi cell 0.133; new combination of seen values 0.083
- unseen differs from nearest training in: taxi cell, target cell 0.500; taxi cell 0.167; target cell 0.125; target cell, walls 0.125; walls 0.050

## drop, six_walls_2p, Ours

- unseen novelty: new combination of seen values 0.733
- unseen differs from nearest training in: straight_clear 0.258; walls 0.258; capped gap 0.100; direction 0.067; walls, straight_clear 0.042; direction, straight_clear 0.008
- wrong cause: merged 0.017
- wrong ground difference: merged: offset to the target not in training (beyond the capped gap) 0.017

Merged states, 2 failing starts. Same abstract state {'direction': '(1, 1)', 'capped gap': '(1, 2)', 'walls': '(True, True, False, False)', 'straight_clear': '(False, True)'}; the table moves ('move', (1, 0)), the test state needs ('move', (-1, 0)). Difference: offset to the target not in training (beyond the capped gap).

```
test:
......
..#...
..#.#.
....#.
T#....
..#..P

training:
....
....
T#.#
...P
```

## drop, six_walls_2p, Ours, pruned

- unseen novelty: new combination of seen values 0.750
- unseen differs from nearest training in: walls 0.633; capped gap 0.083; direction 0.033
- wrong cause: merged 0.033
- wrong ground difference: merged: offset to the target not in training (beyond the capped gap) 0.033

Merged states, 2 failing starts. Same abstract state {'direction': '(1, -1)', 'capped gap': '(2, 2)', 'walls': '(False, True, True, True)'}; the table moves ('move', (1, 0)), the test state needs ('move', (0, -1)). Difference: offset to the target not in training (beyond the capped gap).

```
test:
......
..#...
..#.#.
..T.#.
.#....
P.#...

training:
..T.
....
....
P...
```

Merged states, 1 failing starts. Same abstract state {'direction': '(0, 1)', 'capped gap': '(0, 2)', 'walls': '(True, False, False, True)'}; the table moves ('move', (0, 1)), the test state needs ('move', (-1, 0)). Difference: offset to the target not in training (beyond the capped gap).

```
test:
......
..#...
..#.#.
....#.
.#....
T.#..P

training:
....
....
.#.#
T..P
```

Merged states, 1 failing starts. Same abstract state {'direction': '(1, 1)', 'capped gap': '(1, 2)', 'walls': '(True, True, False, False)'}; the table moves ('move', (1, 0)), the test state needs ('move', (-1, 0)). Difference: offset to the target not in training (beyond the capped gap).

```
test:
......
..#...
..#.#.
....#.
T#....
..#..P

training:
....
....
T#.#
...P
```
