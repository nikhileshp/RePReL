> **OLD, do not use these numbers.** Why, and what replaces them: `results/STATUS.md`.

# Picking the LLM's candidate on held-out maps: result

Plan and bar: PLAN.md. Zero-shot success on the whole task, new larger maps, 5 LLM runs x 5 seeds.

| Pick rule | Gold Miner | CraftWorld | MiniGrid |
|---|---|---|---|
| Rule so far | .45 | .82 | .79 |
| Fewest abstract states | .93 | .87 | .63 |
| Smallest share of new states | .45 | .87 | .79 |
| **Held-out validation** | **.97** | **.86** | **.80** |

Validation minus the rule so far, mean of the three domains: +.19, 95% interval [+.09, +.28]
(resampling LLM runs). The planned bar was +.05. Nearly all of it is Gold Miner. Caveats: Gold
Miner's validation has only 4 to 8 starts per operator; Taxi, Box World, Office and Dungeon World are
not tested; MiniGrid was added to the plan before any of its scores, after the other two.

Exploratory, one seed (`longer_summary.py`, `split_summary.py`): success at 60k to 100k few-shot steps.

| | CraftWorld 10x10 | Gold Miner 8x8 |
|---|---|---|
| Zero-shot | .70 | .81 |
| No split | .36 | .51 |
| Split at counterexamples on the new map (`split0`) | .56 | .51 |
| Split everything | .59 | .54 |
| No split, shrinking learning rate | .68 | .46 |

## Validating all candidates or only the safe ones

Same picks both ways in every run that has a safe candidate: Taxi (through), Box World (around),
CraftWorld go_to (around). Every safe candidate scores 1.00 in validation there, and ties go to the
safe one. In Taxi, validation also avoids one bad pick (six_walls_2p: fewest states .81, both 1.00).
In the other domains no run has a safe candidate, so the two ways are the same by definition.

## Loops (`same_loops.py`, `loops/`)

Greedy rollouts of every candidate on the training and validation maps, by how they fail. Nearly
every loop passes through an unsafe abstract state, but 84% to 98% of the training states are in
one, so that alone says little.

## All seven domains (`summary.py`, PLAN.md "Remaining domains")

"through", saved candidates, no new LLM call. Zero-shot success on the whole task, new test maps
(Taxi: six_walls_2p, used before). LLM: 5 runs; ties by 5 seeds. D2L: one selection per setting.

| | LLM: rule so far | LLM: fewest states | LLM: validation | D2L: greedy | D2L: exact | D2L: validation |
|---|---|---|---|---|---|---|
| Gold Miner | 0.45 | 0.93 | 0.97 | 0.00 | 0.00 | 0.00 |
| CraftWorld | 0.82 | 0.87 | 0.86 | 0.73 | 0.00 | 0.76 |
| MiniGrid | 0.79 | 0.63 | 0.80 | 0.00 | 0.00 | 0.00 |
| Dungeon World | 0.75 | 0.30 | 0.90 | 0.00 | 0.00 | 0.00 |
| Office | 1.00 | 1.00 | 1.00 | 0.49 | 0.00 | 0.88 |
| Box World | 0.53 | 0.80 | 0.96 | 0.61 | 0.00 | 0.64 |
| Taxi | 1.00 | 0.81 | 1.00 | 1.00 | 1.00 | 1.00 |
| Gold Miner, 40 validation maps | 0.45 | 0.93 | 0.97 | - | - | - |

held minus now, 7 domains: +0.163 [0.112 0.22 ] [0.516, 0.038, 0.008, 0.141, 0.0, 0.435, 0.001]

held minus fewest, 7 domains: +0.163 [0.088 0.244] [0.038, -0.007, 0.16, 0.6, 0.0, 0.156, 0.191]
Gold Miner {'now': [0.24, 0.84, 0.88, 0.25, 0.05], 'fewest': [1.0, 0.91, 1.0, 0.84, 0.91], 'held': [0.92, 1.0, 1.0, 0.93, 1.0]}

- The planned bar is met: validation is not below the rule so far in Dungeon World, Office or Box
  World. Office has no room (every rule 1.00).
- Gold Miner with 40 validation maps instead of 4 picks the same candidates in all five runs.
- D2L also gains from validation, mostly in Office. It still fails in Gold Miner, MiniGrid and
  Dungeon World, where for at least one operator no setting works on the validation maps. Its
  candidates are greedy at sizes 4 to 8 and one exact selection at size 8, which stopped at its
  10-minute limit in most cases; exact selections at smaller sizes were not run.
- The interval resamples LLM runs, not maps. The test maps are 2 per size in Box World, 8 elsewhere.
