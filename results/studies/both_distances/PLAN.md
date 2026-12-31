# One abstraction with both distances: plan and cost

Written December 31, 2026, 09:55 UTC. **Plan only: no LLM call, no D2L or GRL run has been made or may start before Nick says yes.** The final
zero-shot scores and the learning curves of "around" go first.

## Why

- Each of our distances fails where the other works. "Around" is infinite as long as the target is walled in by something that the agent
  has to remove: in Gold Miner in 100% of the starts of `reach`, so the agent digs at random. "Through" leads
  into things that the agent has to walk around (CraftWorld, MiniGrid).
- D2L as published has both. Its feature is Distance(C1, R:C, C2) with and without the condition C on the way (arXiv 2101.00692, appendix),
  and GRL takes its features from D2L's system (arXiv 2204.12665; in the authors' generator every relation is used plain and restricted
  by every concept). Our setup gives one of the two at a time.

**Seen before this plan, to be said in the paper:** the scores of both versions on the old test maps and on the small and the larger validation maps,
those of "through" on the final maps, and a trace of Gold Miner's `reach` on the larger validation maps. The idea comes from them.

## What changes

| Method | Now | With both |
|---|---|---|
| LLM | `dist` in one version | `dist` (through) and `dist_free` (around), both explained; `change` accepts either |
| D2L | one relation `step` | `step` and `step_free` in one pool; distances over either |
| GRL | one relation `step` | the same two relations |

- **Prompt:** only the two sentences that say how steps are counted, and one more function name. No hint which one fits which domain. The two
  are explained in the same words as today. Everything else, also the feedback (pi*), stays as in the "around" runs.
- **Target cell:** in our "around" only the cells on the way must be free. In D2L's Distance(at, adjacent:unblocked, X) the target must be free, too, so a
  buried target is never reachable. We keep ours for all methods; the paper says so.
- **Loops, picks, maps:** filter "plan starts", then validation success, fewest abstract states, the earlier one. Same final maps.
- **Feature limit:** D2L keeps sizes 4 to 8. A relation costs the same as before, so no size changes.

## Domains and LLM calls

| Domain | operators | calls (5 runs x 3 rounds) | |
|---|---|---|---|
| Gold Miner | 3 | 45 | first step |
| CraftWorld | 2 | 30 | first step |
| MiniGrid | 3 | 45 | |
| Dungeon World | 2 | 30 | |
| Box World | 2 | 30 | |
| Office | 2 | 30 | has only "through" so far; replaces the 30 calls asked for "around" |
| Taxi | 2 | 0 | nothing blocks the way: both distances are the same |
| **All** | **16** | **210** | first step 75, rest 135 |

Answers that cannot be used are asked again and count: cap 90 for the first step, 250 in all. No further rounds for runs without a loop-free
candidate; such a run counts as failed. At the last 36 Haiku calls (1.7 minutes and .013 dollars each by the command line's own count) this is about
1 hour with 2 calls at a time and 1 dollar for the first step, 3 hours and 3 dollars in all.

## Decision rules, fixed now

Scored on **new larger validation maps**, 16 per size as before but seeds 920 to 935 (Box World 260 and up; for Office a set of its own), because the ones used
until now have been looked at. They are checked against all other sets. Whole task, zero-shot, normal limit, mean over 5 runs, failed run
= 0. "Around" is scored again on the same maps.

1. **After the first step** go on only if Gold Miner is at least .10 above "around" **and** CraftWorld at most .02 below it. Otherwise stop and
   report; the main method stays "around".
2. **After all domains** "both" becomes the main method if its mean over the six domains is above that of "around" **and** no domain is more than .05
   below. Otherwise it is a row next to the main one.
3. Only after 2 is committed are the final maps scored, whatever the rule says. D2L and GRL get both distances in either case, as in their papers.

## Work on this PC

| Part | Time | From |
|---|---|---|
| Code, checks (old prompts and pools must come out again with one distance) | 1 to 2 hours | estimate |
| First step: 75 calls, loop test, picks, new maps | about 4 hours, 2 jobs | calls measured, scoring as for "around" |
| Rest: 135 calls and the same | about 8 hours, 2 jobs | same |
| D2L greedy, optimal steps and slack, 5 runs | 3 to 6 hours, 6 jobs | the runs for "around" take about 2 hours; the pools grow by the distances over the second relation |
| D2L with the solver (one selection) | up to 10 hours and more for the largest operators, 8 threads | measured for "through" |
| GRL: features, choice of size and setting, 5 runs | 1 to 2 days, 3 jobs | rough; the GRL thread has to confirm it |
| Learning curves, normalized and from scratch | about 7 hours at 10 jobs | scaled from "through" |

## What it would replace

If rule 2 is met: the main column (zero-shot and curves) of Ours, and the columns of D2L and GRL. "Around" and "through" become the ablation of the
distance, which exists already: nothing done so far is lost. Unchanged: no abstraction, Taxi, the study of the feedback and
the LLM baselines without distances.
If it is not met: one more row, and D2L and GRL as published.

## Does it fit before January 11?

Yes, if it starts by about January 4. First step: one day. All LLM and greedy D2L runs: two more days. GRL is the longest part (January 6 to 8), the curves run
next to it. The solver version of D2L is the first thing to leave out. The present queue runs until January 3; the first step fits beside
it with 2 jobs.

## Open for Nick

1. The first step (at most 90 Haiku calls): yes or no?
2. Office: ask for both distances at once instead of the 30 calls for "around"? (Then the row "around" has no Office.)

## First step approved

December 31, 2026, 10:59 UTC: Nick chose "Try two domains first" (Gold Miner and CraftWorld, at most 90 Haiku calls). Written 11:03 UTC, before the first
call. Nothing else starts without another yes: no other domain, no D2L or GRL run, no final map with "both".

- **Prompt:** the functions are called `dist_through` and `dist_around` and described with the sentences used so far, with "You can use either, both or
  none". The example for `change` has a placeholder for either. No hint about domains. Everything else is unchanged; the old prompts
  come out byte for byte.
- **Checked:** ten saved candidates (every operator, both versions) score exactly the same with the new function names. The new maps, 16 per size, seeds 920
  to 935 (Gold Miner 8x8, 10x10; CraftWorld 10x10, 12x12, 14x14), are in no other set.
- **Calls:** new round 1, feedback in rounds 2 and 3 as for "around"; 2 at a time.
- **Then:** loop test and picks ("plan starts"), "both" and "around" on the new maps, decision rule 1. Per pick: which distances its code uses.
- **Known by now:** the final zero-shot scores of "around" and "through" (`../learning_rate/RESULT.md`).

## The other four domains approved

December 31, 2026, 15:54 UTC: Nick chose "Run the other four" (MiniGrid, Dungeon World, Box World, Office; about 135 calls, at most 175 more, so 250 in all). Written 16:00
UTC, before the first of these calls. Known: the first step (`RESULT.md`) and the final scores of "around" and "through" in the first five domains.

- **As in the first step:** prompt, calls, loop test "plan starts", picks, "both" and "around" on the same new larger validation maps.
- **New maps**, 16 per size, checked against all other sets: MiniGrid 14x14, 18x18; Dungeon World large room (3 enemy layouts) and 3 enemies; Office 15x12, 18x15, 21x18
  (seeds 920 to 935); Box World three (260 to 275), four (280 to 295), ten (300 to 315).
- **Checked:** all 28 rewritten candidates (14 operators, both versions) score the same as before; the old prompts of Box World are unchanged.
- **Office:** "around" is the thread's 5 runs of today with the picks of `../learning_rate/loop_free` (801d8191); step limit 600.
- **Decision rule 2 as written above.** The decision is committed. Only if "both" becomes the main method, its picks are scored on the final maps, once. Otherwise they are not.
- **D2L and GRL with both distances** are not started; they need another yes.

## Asking again where a run has no loop-free candidate, and a new decision

Written December 31, 2026, 19:39 UTC, before the calls. Nick, 19:37 UTC: "Ask again, then decide". The card said that this "changes the plan after seeing scores".

**To be said openly:** the extra rounds are Nick's rule for runs without a loop-free candidate, given for "around" ("Ask the LLM again", December 31, 03:43 UTC;
`../learning_rate/PLAN.md`, tenth addendum). This plan had left it out ("No further rounds ..."). It is added **after the scores were seen**: "both" had failed rule 2 because
of one such run (Dungeon World .77 against .92, `RESULT.md`). So the decision is made again, on maps that nobody has seen. The first decision and its scores stay in `RESULT.md`.

- **Calls:** Dungeon World `attack_enemy` run 4 and Gold Miner `mine` run 4, the only two operators and runs of "both" without a candidate that passes "plan starts". Rounds 4 to 6 with
  the prompt that shows loops (`same_no_loops`, as for "around"), stop at the first round with a passing candidate, at most 6 calls. If none passes, the run counts as 0.
- **Not equal in one point:** "around" needed no extra rounds, because all its runs are complete under "plan starts" with rounds 1 to 3.
- **Picks:** main rule, for these two again; all others stay. Committed before the scores.
- **Maps:** a third set of larger validation maps for all six domains, 16 per size as before: seeds 940 to 955, Box World three 320 to 335, four 340 to 355, ten 360 to 375, checked against
  all other sets including the second set. "Both" and "around" are scored on them (`scores_new_maps`). The scoring of Office and Box World on the second set was stopped (Office was
  finished, `scores`), because it no longer decides anything.
- **Rule 2 unchanged:** "both" becomes the main method if its mean over the six domains is above "around" and no domain is more than .05 worse. The decision is committed.
  Only then is "both" scored on the final maps, once, and its curves (normalized, from scratch) are queued after "around".
- **No third time:** whatever this gives is the decision. D2L and GRL with both distances need another yes.

## Extra row on the final maps

Written December 31, 2026, 22:35 UTC, before any score of "both" on the final maps. Nick, 22:34 UTC: "Score it as extra row".

**The paper must say:** this row was added after "both" had failed decision rule 2 twice and after its scores on the larger validation maps were known. **"Around" stays the main method,
whatever this gives.** The earlier sections say that "both" is not scored on the final maps if it fails; this section changes that with Nick's yes.

- **Picks:** those of the second decision, unchanged (4685c761; `final/choices.json`): Gold Miner run 4 with the candidate of its extra round, Dungeon World run 4 without a candidate = 0.
- **As for "around":** final maps, 5 seeds for ties, step limits, loop rule, measure. Zero-shot only, six domains, once. No learning curves, no LLM calls, no D2L or GRL.
- **Table:** "both", "around", "through" with its old picks; "both" also over its complete runs; how and in which operator episodes fail (not for Box World).
