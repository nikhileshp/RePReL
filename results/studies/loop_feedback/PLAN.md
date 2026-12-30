# Showing the LLM a loop of its policy

Written Dec 30, 2026, before any LLM call. Nick asked "Should we add information about loops in unsafe
states". Drexler et al. (arXiv 2612.08961) already give loops as feedback, so this is not new; the
question is whether it helps here.

**Why it might.** On the training maps 74% to 82% of the failed runs of saved candidates are loops
(`validation/loops`), while 84% to 98% of the training states are in some unsafe abstract state, so the
feedback does not say which wrong merges stop the agent. Against: the abstract state of the loop was
often shown already, and training maps show no unseen abstract states of larger maps.

**Two sides**, Gold Miner and MiniGrid, version "through", 5 runs, all 6 operators:

- *saved*: the runs of December 29 (`same_facts/proposals_v2`), unchanged.
- *loop*: round 1 is copied from the saved run. Rounds 2 and 3 are asked again (60 Haiku calls) with the
  same prompt plus one loop on a training map: of the best-ranked earlier candidate whose greedy policy
  loops, the shortest loop found, with at most 4 of its states, the abstract state, the action taken and
  the optimal actions. If no earlier candidate loops, the prompt is the old one (counted and reported).

**Main measure.** Success of one operator, zero-shot, on the validation maps (Gold Miner 6x6, MiniGrid
10x10, never shown to the LLM), mean over the candidates of rounds 2 and 3 (a candidate that does not
run counts as 0), then over operators and domains. It is used because the whole task with the
validation pick is already at .97 in Gold Miner and could not show a gain.

**Also:** whole-task zero-shot success on the new larger maps (seeds 200 to 207) with the validation
pick (safe candidates first) and with the rule so far; share of loops; abstract states; unsafe share.

**Supported** if the main measure gains at least .05, and the whole task with the validation pick loses
no more than .02 in either domain. The interval comes from resampling runs. If the main interval
includes 0, the text says so.

**Limits, known before.** Five runs a side; the saved side was asked a day earlier.
