# One learning rate for few-shot: plan

Written December 30, 2026, before any run of this study. No LLM call. Reason: in `same_facts`,
few-shot is often below zero-shot, and success jumps between checkpoints (`exploratory/`).

## Settings

The update is Q(x, b) <- Q(x, b) + a * (target - Q(x, b)) for an abstract state x and action b.

1. `0.1`: a = 0.1, as now
2. `0.01`: a = 0.01
3. `shrink`: a = 0.1 / (1 + n / 50), n = number of updates of this pair (x, b), this one included

Everything else stays: exploration 0.1, discount 0.99, 50,000 steps, success every 5,000 steps,
start from the training values, "through", learning in the abstract table.

## Choice

ONE setting for all seven domains and for both methods: LLM (rule so far, 5 runs) and D2L greedy
(size 8), 3 seeds (0 to 2). LLM candidates: `proposals_v2`, Dungeon World `proposals_v3`.

**Measure:** success on the whole task, mean over the ten checkpoints after step 0. Mean over maps,
seeds and runs within a domain and method, then over the 14 pairs of domain and method. The highest
mean wins; if two are within .005, the one with the higher worst domain-method pair.

**Maps, none of them a test map of the final comparison:**

| Domain | Maps for the choice |
|---|---|
| MiniGrid | held-out validation maps "10x10 few" (branch claude/project-thread-u6f9u9) |
| Box World | held-out validation maps "eight few" (same branch) |
| CraftWorld, Gold Miner, Dungeon World, Office, Taxi | training maps |

The validation maps of the last five domains are among the usual test maps, so they are not used.
On training maps the agent starts from values that were learned on the same maps. That can show
whether a setting damages good values, but hardly whether it learns something new. This may favor
small rates, and is a limit of the choice.

## Test, after the choice

Usual test maps of `same_facts`, all seven domains, LLM (5 runs) and D2L greedy, 5 seeds each:
the chosen setting and 0.1, each with transfer and from scratch, whole curves saved.

- **From scratch:** the same abstraction and setting; every value starts at 0.
- Curves for 0.1 with transfer exist already (`score_proposals_v2`, `score_proposals_v3`) and are
  taken from there after a check that rerunning some of them gives the same numbers.
- If 0.1 is chosen, only the from-scratch runs are new.

Reported per domain and method: zero-shot, last point, mean over the ten checkpoints, from scratch.
No setting is changed after a test score is seen. `exploratory/` was run on test maps (Office,
CraftWorld, MiniGrid) before this plan and suggested the third setting; it is not evidence.

## Addendum: choice on validation maps, test on new maps

Written December 30, 2026, before any run it describes. Nick, Dec 30: "You can use validation to choose
the learning rate." The choice above and its numbers stay. The test run on the usual maps was stopped:
CraftWorld and Dungeon World are complete (`test/`), Office had 6 of 180 jobs; no test score of this
study had been looked at when this was written.

**Success measure.** *Normal limit*: the whole task is done within the step limit the learner has, 300
steps in the five grid domains, and in Taxi and Box World the limit `same_facts` uses (100 steps
per passenger or per lock). It needs no exact solver. *Twice*: done within twice the
steps of the plan's shortest way, the measure of `same_facts` in the grid domains; it needs an exact
solver. Both are read off the same episode. In Taxi and Box World only the normal limit exists.

**Choice.** The same three settings, one setting for everything, mean over the ten checkpoints, 14
domain-method pairs, 3 seeds, LLM (rule so far, 5 runs) and D2L greedy (size 8), same tie rule. The
normal limit decides; the choice under *twice* is shown as a check. Maps: the held-out validation maps
of `results/studies/validation/PLAN.md` in all seven domains: 6x6 few, 8x8, 10x10 few, large room,
new places, eight few (Box World), five_2p (Taxi).

**Final test.** The new test maps of the validation study, not the usual ones: Gold Miner 8x8, 10x10,
12x12 new; CraftWorld 10x10, 12x12, 14x14 new; MiniGrid 12x12, 16x16, 20x20 new; Dungeon World large room
new, 3 enemies new; Office new places new, 6 items new; Box World three, four, ten new; Taxi
six_walls_2p (used before; there is no new Taxi map).

- LLM, 5 runs: the rule so far, and the validation pick. D2L: greedy size 8, and its validation pick.
- **Validation pick with the normal limit:** as in the validation study, but the share of starts from
  which the operator ends in success within the normal limit instead of twice the fewest steps.
  Ties (equal to two decimals): smallest share of unseen states, then the rule so far (LLM) or the
  study's order (D2L). Reported: how many picks differ from the saved ones.
- Zero-shot; few-shot with 0.1, with the chosen setting, and with the chosen setting from scratch.
  5 seeds, whole curves, both measures. If 0.1 is chosen, one few-shot column is left out.

## Second addendum: a learner without abstraction

Written December 30, 2026, before any of its runs, after the first three domains of the final test
(Dungeon World, CraftWorld, Office) had been seen: there the LLM's abstraction from scratch was nearly
as good as with transfer. This baseline shows what the abstraction itself gives.

Q-learning with one table entry per real state, operator call and action; every value starts at 0.
Same operator sequence, rewards, exploration 0.1, discount 0.99, 50,000 steps, checkpoints, starts, maps
and both success measures as the other methods. The new maps of a set are learned together, as for the
others; entries of different maps are separate.

- **Rates:** 0.1, `shrink` = 0.1 / (1 + n / 50), and 1 (the domains are deterministic).
- **Choice:** one setting for all seven domains, on the validation maps, 3 seeds, highest mean over the
  ten checkpoints and seven domains with the normal limit. All three numbers are reported.
- **Test:** the chosen setting, new test maps, 5 seeds.
- **D2L:** skipped in the final test from Gold Miner on, because D2L is being selected again with the
  slack of its paper. Its finished numbers are kept as "old D2L, optimal steps only".

## Addendum: values lowered at the start (Dec 30)
Nick: "Why is learning from scratch doing better than few shot ... If the learning rate is the reason
change it". Traces on two new test maps (MiniGrid 16x16, CraftWorld 10x10, `trace_values.py`) show
that the values from the training maps are above the true values of the larger maps. The most used
action, usually the right one, is corrected first and falls below the others.

- New start `low`: per operator, every carried-over value (and the default of unseen pairs) minus the
  operator's largest value. The order, and so the zero-shot policy, does not change.
- Choice on the VALIDATION maps only (`lowered_start.py`): starts `warm`, `low`, `scratch`; rates
  .1, .01, .1/(1+n/50); validation pick, 5 runs. One start and one rate for all domains: the best mean.
- Then the test maps, up to 1M steps, for `warm`, `low` and `scratch`; all three are reported,
  whatever the result. The idea came from looking at test maps, which has to be said with the result.
