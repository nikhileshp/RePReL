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
