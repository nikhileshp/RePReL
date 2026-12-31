# Learning curves on the final maps: the LLM's abstraction, normalized start

**"Through", picks not filtered for loops, abstraction fixed.** Plan: `../PLAN.md`, seventh addendum. By the later rule of the tenth
addendum (only loop-free candidates) most of these picks would not have been tested. Office (60 curves, 15x12, 18x15, 21x18) is finished, too.

One JSON per domain: `steps` = the checkpoints (0 to 1M); every other key is one curve, `pick|maps|rate|start|seed`:

- `pick`: `llm<run>:<candidate of every operator>`, 5 runs;
- `maps`: grid domains `"10x10 fresh#2"` = the third group of 8 of the 32 maps of that size, learned together. Box World
  `"three fresh 4"` = one map, learned alone;
- `rate` 0.01, `start` `low` (training values minus the operator's largest: "normalized"), `seed` = the group, or map modulo 4.

Values, one per checkpoint, success on the whole task: grid domains `[within the normal limit, within twice the plan]`; Box World one
number (normal limit). The table of `../fresh_long.py table` takes the mean over the groups and runs of a size, then over sizes.

| Domain | curves | groups or maps x sizes x runs |
|---|---|---|
| MiniGrid | 60 | 4 x 3 x 5 |
| CraftWorld | 60 | 4 x 3 x 5 |
| Gold Miner | 60 | 4 x 3 x 5 |
| Dungeon World | 40 | 4 x 2 x 5 |
| Box World | 120 | 8 x 3 x 5 |

**First checkpoint and zero-shot** (`first_checkpoint.txt`): the first checkpoint is the policy with the training values in which an
unseen abstract pair has the mean value. This was equal in all 340 curves (the two "DIFFERENT" CraftWorld lines come from an
older check and were checked again). The zero-shot rule cannot use unseen pairs and is lower in 12 curves: 2 in
CraftWorld (run 0), 10 in Box World (runs 2 and 3).
