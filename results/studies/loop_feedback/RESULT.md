# Loop feedback: result

Not supported (plan and bar: PLAN.md). Main measure, loop minus saved: -.002, 95% interval
[-.06, +.06]; the bar was +.05.

| Success of one operator on the validation maps, candidates of rounds 2 and 3 | Saved | Loop | Rounds with a loop shown |
|---|---|---|---|
| goldminer get | .97 | .99 | 2 of 10 |
| goldminer reach | .84 | .91 | 1 of 10 |
| goldminer mine | .65 | .72 | 10 of 10 |
| minigrid pickup | .83 | .79 | 10 of 10 |
| minigrid unlock | .92 | .93 | 10 of 10 |
| minigrid reach | .71 | .57 | 7 of 10 |

In `reach` of Gold Miner almost no prompt had a loop, so its difference (+.07) shows the size of
chance between two sets of five runs. In `mine`, 8 of the 40 new candidates do not run (0 before).

| Whole task, zero-shot, new larger maps | Saved | Loop |
|---|---|---|
| Gold Miner, validation pick | .97 | .96 |
| MiniGrid, validation pick | .80 | .80 |
| Gold Miner, rule so far | .45 | .62 |
| MiniGrid, rule so far | .79 | .63 |

The new candidates also repeat the test of held-out validation: it is again far ahead of the rule so
far in both domains. Raw LLM replies are not kept in git. Output of `same_loop_compare table`:

    goldminer  get     validation, rounds 2-3: saved 0.969 loop 0.990 [0.94 0.98 1.   1.   0.93] [0.98 1.   1.   1.   0.98]
        saved errors 0, states (median) 9, without a shared optimal action 0.106
        loop  errors 0, states (median) 10, without a shared optimal action 0.104
    goldminer  reach   validation, rounds 2-3: saved 0.840 loop 0.913 [0.99 0.73 0.74 0.92 0.82] [0.89 1.   0.86 0.82 1.  ]
        saved errors 0, states (median) 2, without a shared optimal action 0.333
        loop  errors 0, states (median) 2, without a shared optimal action 0.343
    goldminer  mine    validation, rounds 2-3: saved 0.649 loop 0.719 [0.42 0.74 0.74 0.62 0.72] [0.31 0.78 1.   1.   0.5 ]
        saved errors 0, states (median) 15, without a shared optimal action 0.235
        loop  errors 8, states (median) 16, without a shared optimal action 0.271
    goldminer  whole task, pick held: {'saved': (0.969, [0.92, 1.0, 1.0, 0.93, 1.0]), 'loop': (0.961, [1.0, 0.9, 1.0, 0.91, 1.0])}
    goldminer  whole task, pick now: {'saved': (0.453, [0.24, 0.84, 0.88, 0.25, 0.05]), 'loop': (0.618, [0.15, 0.9, 1.0, 0.05, 1.0])}
    minigrid   pickup  validation, rounds 2-3: saved 0.833 loop 0.788 [0.73 0.88 0.82 0.88 0.86] [0.77 0.73 0.89 0.88 0.67]
        saved errors 0, states (median) 6, without a shared optimal action 0.468
        loop  errors 0, states (median) 7, without a shared optimal action 0.424
    minigrid   unlock  validation, rounds 2-3: saved 0.921 loop 0.930 [0.92 0.91 0.92 0.9  0.95] [0.9  0.96 0.96 0.94 0.88]
        saved errors 0, states (median) 7, without a shared optimal action 0.476
        loop  errors 0, states (median) 7, without a shared optimal action 0.409
    minigrid   reach   validation, rounds 2-3: saved 0.707 loop 0.568 [0.6  0.56 0.75 0.92 0.7 ] [0.4  0.39 0.71 0.86 0.49]
        saved errors 0, states (median) 12, without a shared optimal action 0.477
        loop  errors 0, states (median) 18, without a shared optimal action 0.484
    minigrid   whole task, pick held: {'saved': (0.795, [0.8, 0.8, 0.8, 0.8, 0.79]), 'loop': (0.795, [0.79, 0.8, 0.8, 0.8, 0.8])}
    minigrid   whole task, pick now: {'saved': (0.787, [0.8, 0.8, 0.8, 0.8, 0.75]), 'loop': (0.629, [0.8, 0.0, 0.8, 0.8, 0.76])}
    main measure, loop minus saved [95% interval]: [-0.002 -0.062  0.058]
