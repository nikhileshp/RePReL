# D2L with slack, size 7: the last extension

`run_d2l_slack_k7_long.sh`, no LLM call: Gold Miner mine 10 hours with 8 threads, the new Office 2 hours per operator with 4 threads. Fixed beforehand: no further
extension. None of the three is proven to be the cheapest set. Success on the validation maps with D2L's policy alone / with "+q".

| Operator | Status | Features | Cost | Proven minimum | Training states left out | Validation |
|---|---|---|---|---|---|---|
| goldminer mine | **not solved**: only the whole pool covers all states | 1,127 of 1,127 | 7,232 | 35 | 0 | 0 / 0 |
| office pickup | set found, not proven | 10 | 54 (first run 98) | 36 | 0 | .06 / .08 |
| office deliver | set found, not proven | 7 | 34 (first run 36) | 22 | 0 | .09 / .10 |

Gold Miner mine: after 22 rounds (2.5 hours) the solver's best set of 9 features still failed in most states; the search then started from the whole pool and
made one attempt in the remaining 7 hours without an improvement. The 2-hour run had a set of 60 features, cost 371, that left out 612 of 50,420 states; its
success was 0 too. Gold Miner get and reach are copies of `d2l_slack2_k7`.

For the pick on the validation maps, Office deliver keeps size 4 to 6 with "+q" (.19), pickup takes size 7 with "+q" (.08); Gold Miner does not change (mine 0 at every
size, so the whole task is 0). The code change of the search (it also starts from the sets of the 2-hour run) is in `same_d2l_slack.select` of branch d2l-long.

`goldminer_mine.json`: the list "good" of size 7 is left out here, because the file has 163 MB with it and GitHub takes at most 100. The full file is on Nick's PC,
`/home/nick/Projects/reprel-d2llong/results/studies/validation/d2l_slack2_k7_long/through/goldminer_mine.json`.
