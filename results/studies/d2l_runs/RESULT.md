# Five runs of D2L: result (Dec 31)

Final maps, zero-shot, whole task within the normal step limit, five seeds per run. First run: the
single selection used before. Rule and measure were fixed before the runs (PLAN.md).

| Domain | Ours | D2L (greedy), five runs | D2L (greedy, slack), five runs | mean |
|---|---|---|---|---|
| Gold Miner | .96 | .00 .01 .00 .00 .03 | .46 .39 .37 .50 .12 | .37 [.24, .47] |
| Dungeon World | .84 | 0 0 0 0 0 | .42 .35 .35 .51 .37 | .40 [.31, .49] |
| CraftWorld | .98 | .85 .79 .84 .86 .85 | .99 .99 .99 .86 .89 | .94 [.88, .99] |
| MiniGrid | .92 | 0 .01 0 0 .01 | .91 .91 .90 .91 .91 | .91 [.86, .95] |
| Office | .97 | .15 0 .01 .08 .15 | 1 1 1 1 1 | 1.00 |

All of this uses distances through obstacles. Box World and Taxi have one run: their training data are
all states with exact values, so every run would select the same features.

Ours minus greedy with slack: Gold Miner +.59 [.46, .74], Dungeon World +.45 [.36, .54].

## A tie in the pick rule costs D2L points in Gold Miner (looked at after the test)

Every feature size is a candidate without and with the fallback to the highest mean Q-value. In
Gold Miner the two often tie on the validation maps, and the rule's last step takes the one without,
which then has no action in some states of the larger maps. With the fallback in every such tie
(`ties_<domain>.json`): Gold Miner .79 .52 .43 .83 .15, mean .54; Dungeon World .42 .35 .35 .51 .37,
mean .40. Ours is still ahead by about .42 in Gold Miner.

The runs on 1M and 3M steps in `../sample_efficiency` reach .77 and .75 with a different rule for
ties (fewer steps on the validation maps), so they do not show that less data is better.
The rule was not changed after the test. Both numbers should be given.
