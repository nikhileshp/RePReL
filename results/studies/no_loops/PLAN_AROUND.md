# "No loops" as the feedback, distance "around"

Written Jan 1, 2027, 16:50 UTC, before any of these calls. Nick, 16:41 UTC: "No loop around should be tested".

**Calls.** `same_no_loops` with `SAME_VERSION=around`: rounds 2 and 3 again after the saved round 1, five runs, six domains, 14 operators: at most 140
Haiku calls, repeats included. Taxi is the same for both distances, so its runs with "through" stand in both tables. Prompt, goal, scores and examples are those of the first study
(`PLAN.md`): loops and failures count from every training state, so that only the distance differs between the two.

**Measures**, as for the other sides of the main table (`../main/PLAN.md`):

1. Whole task on the final maps, under both pick rules (with the loop check, and validation only). Comparisons: no loops minus no feedback, and minus
   optimal actions. Claimed only if the 95% interval excludes 0; against no feedback also at least +.05.
2. Share of usable candidates of rounds 2 and 3 before any pick (validation success at least .98), 16 operators, `same_main usable`. This measure was chosen after
   seeing no feedback (.76) and optimal actions (.84) with "around".

**If a round is missing** because an answer could not be read and the calls are used up, the domain is reported as not complete and Nick is asked.
