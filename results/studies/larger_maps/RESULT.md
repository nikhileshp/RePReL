# Result: telling the LLM what changes on larger maps

Plan and decision rule: `PLAN.md`, fixed before the runs. All numbers: `proposals/table.md`. Five runs
per side; difference = larger - exact with a 97.5% interval from resampling runs.

| pick | measure | exact sizes | larger maps | difference | 97.5% interval |
|---|---|---|---|---|---|
| rule so far | zero-shot success | .138 | .406 | +.268 | [+.012, +.507] |
| rule so far | few-shot success | .417 | .648 | +.231 | [+.015, +.427] |
| rule so far | unseen states on test maps | .304 | .108 | -.196 | [-.290, -.101] |
| smallest share of new states | zero-shot success | .672 | .774 | +.102 | [-.206, +.391] |
| smallest share of new states | few-shot success | .586 | .681 | +.096 | [-.117, +.304] |
| fewest abstract states | zero-shot success | .743 | .677 | -.066 | [-.337, +.192] |
| fewest abstract states | few-shot success | .515 | .603 | +.088 | [-.184, +.339] |

**By the rule of the plan the new prompt helps**, under the pick rule that the method uses today: the
zero-shot interval is entirely above 0 and the few-shot interval is not entirely below 0. Under the
two other pick rules the plan's rule says undecided.

- The gain comes from Gold Miner (zero-shot 0 against .565). CraftWorld is slightly lower with the new
  prompt (.277 against .247, few-shot .696 against .594).
- Runs differ a lot: the five Gold Miner runs with the new prompt reach 1.00, .03, 1.00, 0 and .80.
  The lower ends of both intervals are close to 0.
- The picks have more training states without a shared optimal action (+.042 [+.022, +.062]). Safe
  picks: only CraftWorld go_to has any, 3 of 5 with the exact sizes and 2 of 5 with the new prompt.
- The features could use coordinates and capped distances. The result need not carry over to a
  setting without them.
