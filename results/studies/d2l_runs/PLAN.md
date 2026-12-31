# Five runs of D2L in the final zero-shot figure

Written on Dec 31, 04:00 UTC, before any of these runs.

**Why.** The figure has five LLM runs of Ours but one feature selection of each D2L version. In
Gold Miner, greedy D2L with slack scores .46 with that selection, and .77 and .75 as the mean of
five selections on 1M and 3M steps (`../sample_efficiency/d2l`). One selection is not enough.

**What.** Gold Miner and Dungeon World first, then the other domains. D2L (greedy) and greedy D2L
with slack; the solver version needs hours per operator and stays at one selection.

- The greedy has no chance in it, so its runs differ in the training data. Run 0 is the saved
  selection. Runs 1 to 4 collect new data with seeds 1 to 4, the same acting rules and the same
  number of steps as run 0. (Check: seed 0 gives the saved data again.)
- Features of size 4 to 8, generated and selected on the run's own data.
- Pick, final maps, seeds and both measures: `../no_feedback/FINAL_TEST.md`.
- The figure will show the mean over runs 0 to 4, whatever the result. The single-selection values
  stay in their files and in the table.

**Not equal.** The five runs of Ours share one data set and differ in the LLM's answers. Those of
D2L differ in the data. Both intervals resample runs and maps.

**Box World and Taxi (checked Dec 31, 07:15 UTC).** Their training data are all states of the
training maps with the exact Q*, not samples. The greedy has no chance in it, so another run would
select the same features. They stay at one run, and their intervals resample the maps only.

## Distances around obstacles (written Dec 31, 08:35 UTC, before any of these selections)

Nick, Dec 31 08:16 UTC: "use around mainly but we will need to decide later since i need to check if
the baselines do the exact same (shortest path distance) in the original paper".

- Same data, sizes, slack, greedy, pick rule and validation maps as above; only the relation `step`
  changes (`SAME_VERSION=around`). Runs 0 to 4 in Gold Miner, CraftWorld, MiniGrid and Dungeon World,
  one run in Box World (complete data). Run 0 uses the data of the first selection.
- Taxi has nothing in the way and Office's LLM runs have "through" only, so both keep their results.
- The final maps stay closed: `test` refuses this version until the thread on larger maps has
  committed its rule and Nick has confirmed the distance. The choice may not depend on scores.
- The LLM's candidates for "around" pass a loop filter before validation (`learning_rate/PLAN.md`,
  tenth addendum). D2L has no such filter there, so none is added here.
- **Decided (Nick, Dec 31 08:26 UTC): "show both distances but main is around".** The plot and the table
  use "around" for every method, with "through" next to it. The final maps are opened for "around" once
  the thread on larger maps has committed its rule.
- The rule is committed (same-facts-runs, cc136b61 and db7d4d69, 08:27 UTC), so `test` is open for this version.
