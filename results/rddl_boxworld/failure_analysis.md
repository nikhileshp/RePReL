# Box World: why strict zero-shot start states fail

Shares of all start states. Categories and causes are defined in reprel/rddl/failure_core.py. Rollouts end after 100 steps. Policy: the abstract action with the highest mean training Q* among those that exist in the state.

| op | test set | method | success | unseen, moves optimal before | wrong move, then unseen | wrong moves only | success if unseen fixed | success if wrong moves fixed |
|---|---|---|---|---|---|---|---|---|
| pick_key | new6 | Ours | 0.758 | 0.223 | 0.008 | 0.012 | 0.961 | 0.777 |
| pick_key | new6 | Held-out pick r10c0 | 0.980 | 0.000 | 0.000 | 0.020 | 0.980 | 1.000 |
| pick_key | new6 | D-FOCI | 0.662 | 0.323 | 0.015 | 0.000 | 0.984 | 0.662 |
| pick_key | eight | Ours | 0.795 | 0.177 | 0.001 | 0.027 | 0.973 | 0.819 |
| pick_key | eight | Held-out pick r10c0 | 0.980 | 0.000 | 0.000 | 0.020 | 0.980 | 1.000 |
| pick_key | eight | D-FOCI | 0.663 | 0.283 | 0.008 | 0.045 | 0.955 | 0.683 |
| pick_key | three | Ours | 0.662 | 0.335 | 0.001 | 0.003 | 0.997 | 0.661 |
| pick_key | three | Held-out pick r10c0 | 0.966 | 0.000 | 0.000 | 0.034 | 0.966 | 1.000 |
| pick_key | three | D-FOCI | 0.589 | 0.354 | 0.010 | 0.047 | 0.951 | 0.595 |
| unlock | new6 | Ours | 0.606 | 0.394 | 0.000 | 0.000 | 1.000 | 0.606 |
| unlock | new6 | Held-out pick r1c1 | 0.955 | 0.000 | 0.000 | 0.045 | 0.955 | 1.000 |
| unlock | new6 | D-FOCI | 0.250 | 0.659 | 0.091 | 0.000 | 1.000 | 0.250 |
| unlock | eight | Ours | 0.893 | 0.107 | 0.000 | 0.000 | 1.000 | 0.893 |
| unlock | eight | Held-out pick r1c1 | 0.992 | 0.000 | 0.000 | 0.008 | 0.992 | 1.000 |
| unlock | eight | D-FOCI | 0.885 | 0.115 | 0.000 | 0.000 | 1.000 | 0.885 |
| unlock | three | Ours | 0.689 | 0.311 | 0.000 | 0.000 | 1.000 | 0.689 |
| unlock | three | Held-out pick r1c1 | 0.993 | 0.007 | 0.000 | 0.000 | 1.000 | 0.993 |
| unlock | three | D-FOCI | 0.696 | 0.304 | 0.000 | 0.000 | 1.000 | 0.696 |

## pick_key, new6, Ours

- unseen novelty: new combination of seen values 0.231
- unseen differs from nearest training in: down 0.055; up 0.052; right 0.047; direction 0.041; left 0.035
- wrong cause: choice 0.019
- wrong ground difference: choice: same offset, objects or edges differ next to the agent 0.010; choice: offset to the target not among the training members 0.008; choice: same offset, objects or edges differ two cells from the agent 0.002

## pick_key, new6, Held-out pick r10c0

- wrong cause: unsafe 0.020
- wrong ground difference: unsafe: same offset, objects or edges differ two cells from the agent 0.014; unsafe: same offset, objects or edges differ next to the agent 0.007

## pick_key, new6, D-FOCI

- unseen novelty: new value: neighbour contents 0.292; new combination of seen values 0.046
- unseen differs from nearest training in: neighbour contents 0.338
- wrong cause: choice 0.014; merged 0.001
- wrong ground difference: choice: same offset, objects or edges differ two cells from the agent 0.014; merged: same offset, objects or edges differ two cells from the agent 0.001; merged: offset to the target not among the training members 0.000

Merged states, 1 failing starts. Same abstract state {'neighbour contents': "('cell', 'cell', 'cell', 'lock', 'locked_key', 'cell', 'cell', 'cell')", 'direction': 'se', 'done': 'False'}; the table moves (0, 1), the test state needs (0, -1). Difference: same offset, objects or edges differ two cells from the agent.

```
test:
......
......
......
....A.
....KL
GL...X

training:
......
..A...
..KL..
...X..
....GL
......
```

Merged states, 1 failing starts. Same abstract state {'neighbour contents': "('gem', 'lock', 'cell', 'cell', 'cell', 'cell', 'cell', 'cell')", 'direction': 'se', 'done': 'False'}; the table moves (0, 1), the test state needs (0, -1) or (1, 0). Difference: offset to the target not among the training members.

```
test:
....GL
....A.
......
......
....KL
.....X

training:
.GL...
.A....
......
......
..X...
.KL...
```

## pick_key, eight, Ours

- unseen novelty: new combination of seen values 0.178
- unseen differs from nearest training in: direction 0.063; left 0.056; up 0.045; right 0.009; down 0.004
- wrong cause: choice 0.028
- wrong ground difference: choice: same offset, objects or edges differ outside the 5x5 window 0.019; choice: offset to the target not among the training members 0.007; choice: same offset, objects or edges differ next to the agent 0.001; choice: same offset, objects or edges differ two cells from the agent 0.000

## pick_key, eight, Held-out pick r10c0

- wrong cause: unsafe 0.020
- wrong ground difference: unsafe: same offset, objects or edges differ next to the agent 0.008; unsafe: same offset, objects or edges differ two cells from the agent 0.007; unsafe: same offset, objects or edges differ outside the 5x5 window 0.004; unsafe: offset to the target not among the training members 0.001

## pick_key, eight, D-FOCI

- unseen novelty: new value: neighbour contents 0.272; new combination of seen values 0.019
- unseen differs from nearest training in: neighbour contents 0.292
- wrong cause: unsafe 0.046; merged 0.005; choice 0.002
- wrong ground difference: unsafe: same offset, objects or edges differ two cells from the agent 0.018; unsafe: offset to the target not among the training members 0.015; unsafe: same offset, objects or edges differ outside the 5x5 window 0.014; merged: offset to the target not among the training members 0.003; choice: offset to the target not among the training members 0.002; merged: same offset, objects or edges differ two cells from the agent 0.001

Merged states, 3 failing starts. Same abstract state {'neighbour contents': "('cell', 'cell', 'cell', 'cell', 'cell', 'wall', 'wall', 'wall')", 'direction': 'ne', 'done': 'False'}; the table moves (0, 1), the test state needs (-1, 0). Difference: offset to the target not among the training members.

```
test:
..X.....
........
........
........
.GL.....
........
A...KL..
........

training:
..X...
......
..KL..
......
A...GL
......
```

Merged states, 1 failing starts. Same abstract state {'neighbour contents': "('cell', 'cell', 'cell', 'wall', 'wall', 'wall', 'wall', 'wall')", 'direction': 'ne', 'done': 'False'}; the table moves (-1, 0), the test state needs (0, 1). Difference: offset to the target not among the training members.

```
test:
........
........
........
........
.GL.....
........
....KLX.
A.......

training:
......
......
......
.GL...
.....X
A..KL.
```

Merged states, 1 failing starts. Same abstract state {'neighbour contents': "('cell', 'cell', 'cell', 'wall', 'wall', 'wall', 'cell', 'cell')", 'direction': 'ne', 'done': 'False'}; the table moves (-1, 0), the test state needs (0, 1). Difference: offset to the target not among the training members.

```
test:
........
........
........
........
.GL.....
........
....KLX.
.A......

training:
......
......
......
.GL...
.....X
.A.KL.
```

## pick_key, three, Ours

- unseen novelty: new combination of seen values 0.313; new value: up 0.023
- unseen differs from nearest training in: direction 0.088; up 0.088; left 0.066; right 0.059; down 0.035
- wrong cause: choice 0.003
- wrong ground difference: choice: same offset, objects or edges differ next to the agent 0.002; choice: offset to the target not among the training members 0.001; choice: same offset, objects or edges differ two cells from the agent 0.001

## pick_key, three, Held-out pick r10c0

- wrong cause: unsafe 0.034
- wrong ground difference: unsafe: same offset, objects or edges differ next to the agent 0.022; unsafe: same offset, objects or edges differ two cells from the agent 0.011; unsafe: offset to the target not among the training members 0.001

## pick_key, three, D-FOCI

- unseen novelty: new value: neighbour contents 0.322; new combination of seen values 0.043
- unseen differs from nearest training in: neighbour contents 0.364
- wrong cause: unsafe 0.037; merged 0.020
- wrong ground difference: unsafe: same offset, objects or edges differ two cells from the agent 0.029; merged: offset to the target not among the training members 0.014; unsafe: offset to the target not among the training members 0.008; merged: same offset, objects or edges differ two cells from the agent 0.005

Merged states, 12 failing starts. Same abstract state {'neighbour contents': "('cell', 'cell', 'cell', 'locked_key', 'cell', 'wall', 'wall', 'wall')", 'direction': 'se', 'done': 'False'}; the table moves (0, 1), the test state needs (1, 0). Difference: offset to the target not among the training members.

```
test:
GL.....
.......
A......
.KL....
.X.....
...KL..
.......

training:
.GL...
......
......
......
A.....
.KLX..
```

Merged states, 3 failing starts. Same abstract state {'neighbour contents': "('cell', 'cell', 'cell', 'cell', 'cell', 'wall', 'wall', 'wall')", 'direction': 'ne', 'done': 'False'}; the table moves (0, 1), the test state needs (-1, 0). Difference: offset to the target not among the training members.

```
test:
GLX....
.......
.......
.KL....
.......
A..KL..
.......

training:
..X...
......
..KL..
......
A...GL
......
```

Merged states, 1 failing starts. Same abstract state {'neighbour contents': "('cell', 'cell', 'cell', 'wall', 'wall', 'wall', 'wall', 'wall')", 'direction': 'ne', 'done': 'False'}; the table moves (-1, 0), the test state needs (0, 1). Difference: same offset, objects or edges differ two cells from the agent.

```
test:
GL.....
.......
.......
.KL....
.......
...KLX.
A......

training:
......
......
......
.GL...
.....X
A..KL.
```

## unlock, new6, Ours

- unseen novelty: new combination of seen values 0.394
- unseen differs from nearest training in: right 0.152; direction 0.106; left 0.053; capped distance 0.038; up 0.030; down 0.015

## unlock, new6, Held-out pick r1c1

- wrong cause: unsafe 0.045
- wrong ground difference: unsafe: same offset, objects or edges differ next to the agent 0.045

## unlock, new6, D-FOCI

- unseen novelty: new value: neighbour contents 0.553; new combination of seen values 0.197
- unseen differs from nearest training in: neighbour contents 0.598; direction 0.152
- wrong cause: choice 0.091
- wrong ground difference: choice: offset to the target not among the training members 0.091

## unlock, eight, Ours

- unseen novelty: new combination of seen values 0.107
- unseen differs from nearest training in: capped distance 0.066; direction 0.033; down 0.008

## unlock, eight, Held-out pick r1c1

- wrong cause: unsafe 0.008
- wrong ground difference: unsafe: same offset, objects or edges differ next to the agent 0.008

## unlock, eight, D-FOCI

- unseen novelty: new combination of seen values 0.057; new value: neighbour contents 0.057
- unseen differs from nearest training in: neighbour contents 0.115

## unlock, three, Ours

- unseen novelty: new combination of seen values 0.311
- unseen differs from nearest training in: capped distance 0.096; up 0.089; direction 0.089; left 0.030; down 0.007

## unlock, three, Held-out pick r1c1

- unseen novelty: new combination of seen values 0.007
- unseen differs from nearest training in: toward_c 0.007

## unlock, three, D-FOCI

- unseen novelty: new value: neighbour contents 0.200; new combination of seen values 0.104
- unseen differs from nearest training in: neighbour contents 0.304
