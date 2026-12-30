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
