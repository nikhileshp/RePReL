# How many picks would the learning check change?

December 31, 2026, 20:43 UTC. Measured on training maps only, as in `PLAN.md` (5,000 steps, seeds 0 to 2, threshold .95 of the success before learning). **No pick was changed.** The idea
came after the curves on the final maps had been seen.

| domain, version | picks | fail the check | another candidate passes | none passes | which (success before and after learning) |
|---|---|---|---|---|---|
| minigrid, around | 15 | 2 | 2 | 0 | run 0 pickup: 1.00 to 0.43; run 3 unlock: 1.00 to 0.76 |
| dungeon, around | 10 | 0 | 0 | 0 |  |
| craftworld, around | 10 | 0 | 0 | 0 |  |
| goldminer, around | 15 | 5 | 5 | 0 | run 0 reach: 1.00 to 0.58; run 1 reach: 1.00 to 0.58; run 2 reach: 1.00 to 0.58; run 3 reach: 0.83 to 0.56; run 4 reach: 1.00 to 0.58 |
| office, around | 10 | 2 | 2 | 0 | run 0 deliver: 1.00 to 0.13; run 4 deliver: 1.00 to 0.13 |
| boxworld, around | 10 | 2 | 2 | 0 | run 4 pick_key: 1.00 to 0.10; run 0 unlock: 1.00 to 0.01 |
| minigrid, both | 15 | 0 | 0 | 0 |  |
| dungeon, both | 9 | 1 | 1 | 0 | run 1 get_key_in_door: 1.00 to 0.92 |
| craftworld, both | 10 | 0 | 0 | 0 |  |
| goldminer, both | 15 | 0 | 0 | 0 |  |
| office, both | 10 | 1 | 1 | 0 | run 3 deliver: 1.00 to 0.91 |
| boxworld, both | 10 | 1 | 1 | 0 | run 4 pick_key: 1.00 to 0.10 |

- **"Around": 11 of 70 picks would change, in 11 of 30 runs;** in every one another loop-free candidate passes with 1.00. "Both": 3 of 69.
- **Against the curves on the final maps** (known before): the check finds all 5 Gold Miner runs, Box World 0 and 4, Office 0 and 4 (two of the three worst), and MiniGrid 0 and 3, the two that dip most. It misses
  Office 3 (.42 after 1M steps), Office 1 and 2 (.67, .75) and CraftWorld 2 (.72), which fall later or on larger maps only. It raises no alarm in Dungeon World, where learning helps.
- Time: about 9 minutes with one job for all 139 picks.

# The second cause of the drops (diagnosis on training maps)

Picks with a drop that do not label the last step wrongly. Two questions were asked first: are two actions almost equal at the start, and do merged states with different values pull the best action down?

- **Gold Miner, `reach`, runs 0 to 2 and 4: both.** The state is "laser in hand, no free way to the gold" until the last rock is gone. "Shoot a rock without progress" (-.86) and "walk without progress" (-.90) are almost
  equal. Both lead back to the same abstract state, so their learning targets are the same, and learning cannot see that shooting opens the way. Walking is possible far more often (4,157 updates against
  152), its value gets ahead (1.76 against -.29), and the agent walks forever. Success on the training maps .58, with every seed.
- **MiniGrid, runs 0 (`pickup`) and 3 (`unlock`): the shift of the start.** The normalized start puts all values about 11 below what learning finds. All must rise, and actions that are tried often rise first: in run 3
  "turn to the door's cell" is best at the start (-.55), but after 5,000 steps it is at .93 (105 updates) behind "move closer" at 4.97 (1,063). With the unshifted start both runs stay at 1.00 with all seeds.
  In Gold Miner the unshifted start does not help. The drop in MiniGrid is temporary: .81 after 50,000 steps, .94 after 1M.
- **Merged states alone do not tell the runs apart:** the true values within the best action differ by .3 to .4 (standard deviation) in failing and in lasting picks alike.
- Office 1 and 2 and CraftWorld 2 are not explained; they hold for 5,000 steps on the training maps.
