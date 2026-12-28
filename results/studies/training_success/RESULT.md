# Result (Dec 24, 2026): not supported

Numbers in table.md, rule and criteria in PLAN.md.

- Zero-shot and few-shot averaged, against the current picks: MiniGrid +.17, Craft World +.07,
  Office .00, Dungeon World -.04, Gold Miner -.15. A gain of .05 in two domains, not three.
- Losses above .05: Gold Miner (zero-shot .29 to .06, few-shot .44 to .36) and Dungeon World
  few-shot (.80 to .72).
- Better on average than the smallest Q-value error: zero-shot .31 against .15, few-shot .57
  against .54.
- The worst of the five runs improves zero-shot only in Craft World (.05 to .09) and MiniGrid
  (0 to .23).
- Many ties on training: in Gold Miner four of the five runs already scored .83 to .84, the
  highest score any pick reached, with the current picks. Two of them succeed on the larger maps
  and two do not. In the failing ones the episodes end in an abstract state never seen in training,
  which no score on the training maps shows. Ties then went to the smallest Q-value error, which
  replaced a pick of 214 states in all (zero-shot .76) by one of 2,052 states (zero-shot 0).

Not done: Blocksworld again with this wording; Taxi and Box World (the Box World picks already
succeed from 90 to 98 % of the training starts).

## MiniGrid 16x16 with 200,000 few-shot steps (Dec 28)

Asked by Nick: does few-shot have too few samples? minigrid_16x16_200k.json, success every 10,000
steps; five proposal runs, five seeds.

| Steps | 0 | 10,000 | 50,000 | 100,000 | 200,000 |
|---|---|---|---|---|---|
| Current picks | .69 | .11 | .53 | .73 | .75 |
| Training success | .85 | .24 | .83 | .96 | .93 |

More steps bring the current picks of runs 1 to 3 to 1.00. Runs 4 and 5 stay at .30 and .45 and
keep going up and down, so samples are not the whole reason there.
