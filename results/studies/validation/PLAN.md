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
