# Picking the LLM's candidate on held-out maps

Written Dec 30, 2026, before any score. Asked by Nick ("Held out validation, how could we add that",
"Validate on few test on more"). No LLM call: the saved candidates of December 29
(`same_facts/proposals_v2`, version "through", 5 runs, 12 candidates per operator and run).

| | Gold Miner | CraftWorld |
|---|---|---|
| Training (unchanged) | 3x3 to 4x4 | 4x4 to 6x6 |
| Validation: one size, 4 maps | 6x6, seeds 100 to 103 | 8x8, seeds 100 to 103 |
| Test: three sizes, 8 maps each | 8x8, 10x10, 12x12, seeds 200 to 207 | 10x10, 12x12, 14x14, seeds 200 to 207 |

The validation maps are among the test maps used so far, which have been looked at. No test map has
been used before. CraftWorld's extra objects: 15 to 25 on 10x10 (as before), 22 to 36 on 12x12, 30 to
49 on 14x14 (the same density). The LLM never sees a validation map.

**Pick.** For each run and operator, every working candidate acts on the validation maps without
learning (at most 200 starts, five seeds, an unseen abstract state fails). Take the highest share of
starts finished within twice the fewest steps. Shares equal to two decimals are ties, broken by the
smallest share of starts that stop at an unseen abstract state, then by the rule so far.

**Compared with** the rule so far (safe with the smallest Q-value error, else the smallest share of
unsafe training states); also shown: the fewest abstract states, and the smallest share of new
abstract states on the largest training maps.

**Measure.** Success on the whole task, 100 starts per size, five seeds, mean over the three test
sizes and the five runs. Zero-shot decides; few-shot (50,000 steps) is reported.

**Supported** if zero-shot gains at least .05 over the rule so far on average over the two domains and
neither domain loses more than .05. The interval comes from resampling the runs within each domain;
if it includes 0, the text says so.

Also reported: the best validation share when only the candidates of round 1, or of rounds 1 and 2,
may be picked.

If a size is too slow, it is replaced by a smaller new one before its scores are seen, and noted here.

## Added after the first two domains, before any MiniGrid score

MiniGrid, because "fewest abstract states" did worse there than the rule so far (.79 against .98 on
December 29). Zero-shot only. Validation: 10x10 with one extra key, 4 maps (seeds 100 to 103). Test:
12x12, 16x16 and 20x20 with one extra key, 8 maps each (seeds 200 to 207). Same pick and measure. The
question: does validation stay within .05 of the rule so far, where "fewest" does not?

## Added after the first few-shot seed (exploratory, not in the plan)

Nick asked for more few-shot steps, suspecting unseen abstract states. `same_longer.py` runs the
same picks for 300,000 steps and counts the steps in abstract pairs that training never saw, and
repeats 100,000 steps with a learning rate that shrinks (.1 * 1000 / (1000 + n)). One seed, Gold
Miner 8x8 and CraftWorld 10x10 only. Results in `longer/`.

`same_split.py` (also exploratory): the abstraction may change on the new map. `split` started the
split states from values that learning had already damaged and is kept only for the record;
`split0` starts them from the training values. Results in `split/`.

## Remaining domains, more validation maps, and D2L (written before any of these scores)

No new LLM call. "through" only. Asked for by the project's coordinator on December 30, not by Nick.

| | Validation | Test, all new maps |
|---|---|---|
| Dungeon World (`proposals_v3`, with the door) | large room, 2 enemies, 4 maps (seeds 100, 101) | large room, 2 enemies, 8 maps (200 to 202); 3 enemies, 8 maps (200 to 207) |
| Office | 3 items, 4 maps (100 to 103) | 3 items, 8 maps (300 to 307); 6 items, 8 maps (400 to 407) |
| Box World | 8x8, 2 boxes, 4 new maps (14 to 17) | 7x7 with 3 boxes (20, 21); 8x8 with 4 boxes (22, 23); 10x10 with 2 boxes (24, 25) |
| Taxi, CraftWorld, MiniGrid, Gold Miner | as above | as above |

The size of a Dungeon World and an Office map is fixed, so only the enemies and the items grow. Their
validation maps were test maps before, and some of their scores are known (December 30).

**Pick.** Validation picks among the safe candidates of the run and operator, and among all 12 if none
is safe. Ties as before. Compared with the rule so far and the fewest abstract states.

**Holds in the remaining domains** if validation is at most .05 below the rule so far in each of
Dungeon World, Office and Box World. Over all seven domains the mean gain and its interval
(resampling runs within each domain) are reported.

**Gold Miner with 40 validation maps** (6x6, seeds 100 to 139) instead of 4; same test maps, whose
scores for the old picks are known. Holds if success stays within .05 of the pick with 4 maps.

**D2L.** It has one abstraction per setting, so its candidates are its settings: the greedy selection
with features of size at most 4, 5, 6, 7 and 8, and the saved exact selection at size 8 (stopped at
its 10-minute limit in most cases). Six per operator, against 12 for the LLM. Same validation maps, same
pick (ties: smallest unseen share, then fewest uncovered pairs, then the smaller size). Compared with
D2L as reported so far (greedy at size 8, and exact at size 8). All seven domains, 5 seeds for ties.
D2L is not given new exact selections, and that is said wherever the numbers are used.

If a Box World map is too large to build, it is replaced by the next seed or a smaller size before
any score, and noted here.

## D2L with its slack, and goal-reaching abstractions (Dec 30)

- **D2L again** (Nick: "Rerun d2l and use that d2l slack"). Our selection counted only optimal transitions as good.
  The paper lets the solver choose them, as long as V falls along each and V*(s) <= V(s) <= 2 V*(s). Now
  `d2l_slack.py` does the same. Features of size at most 8 get 10 minutes, sizes 4 to 7 get 200 s each, one thread.
  D2L's own policy is used (any good transition, stop if there is none). A second rule takes the highest mean
  Q-value where no transition is good. The size and the rule are picked on the validation maps, by success within the
  normal step limit as for the LLM; the pick by twice the fewest steps is kept as a check. Fixed before any test
  score. "paper" is size 8 with D2L's own policy.
  Where a larger size ran out of time with a more expensive selection than a smaller size, the smaller one's is
  used for it (its features are in the larger pool). Added before any validation or test score was made.
- **Goal-reaching test** of every saved LLM candidate (Nick: "Do it for all domains. Also count the number of
  verification steps and the number of possible policies checked"): does some policy on the abstraction reach the
  goal from every training state within twice the fewest steps? `goal_reaching.py` defines the groups and counts.
- Both: `run_d2l_slack.sh`.
- **D2L with slack again, size 7 and more time** (Nick, Dec 30, after the first scores: "Either reduce feature size or
  increase time and rerun"). Both are done: features of size at most 7, and 2 hours with 4 threads for the 7 of 16
  operators whose size 7 was not finished in 200 s with one thread. Not smaller than 7, because the distance from the
  agent to the operator's object has size 7. Sizes 4 to 7 are the candidates; pick and tests as above.
  "paper" is now size 7 with D2L's own policy. The new test maps' scores for the first selections were known before
  this rerun, so it is reported as such. An operator that is still not finished is named, with its cost and lower
  bound. First results stay in `d2l_slack2/`, these are in `d2l_slack2_k7/`: `run_d2l_slack_k7.sh`.

## Greedy D2L with slack (Dec 30, before any run)

- Nick: "Is it possible to do d2l greedy with slack", then "Yes" to building it. `d2l_greedy_slack.py`; our own
  variant, since the published D2L uses a solver. Sizes 4 to 8, the same training data, features, validation maps,
  policy ("" and "+q") and pick rule as D2L with slack. No parameter is tuned on the validation or test maps.
- **Rule.** CraftWorld and Gold Miner first (five operators). All seven domains and the new test maps are run only if
  the mean over the five operators of the success within twice the fewest steps on the validation maps, each at its
  best size, is higher than for the greedy selection with optimal transitions only (sizes 4 to 8). The larger number
  of settings of the slack variant (10 against 5) favors it, so the comparison with "+q" only is reported too.
- **Changed after the first validation scores of CraftWorld, before any test score.** The first version took the
  highest value (success of the policy on the training states). For `go_to` it chose the distance to the sticks over
  the distance to P, for one or two training states more, and reached .41 on the validation maps; `pick` reached .84.
  The greedy selection with optimal transitions breaks ties by the fewest abstract states, which the first version
  left out. Second version: values within .01 count as equal, then the fewest classes, and a feature has to add .01.
  Both versions are kept (`d2l_greedy_slack2`, `d2l_greedy_slack2_tol`), and the validation maps choose one version for
  all domains.
- **Version chosen on the validation maps, before any test score:** the second (tolerance .01). It is at least level
  with the first in all operators of CraftWorld, Gold Miner (`get`, `reach`), MiniGrid, Dungeon World and Office.
