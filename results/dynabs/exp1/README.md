# Experiment 1: does the loop turn a starting DBN into an exact abstraction?

Domain type: deterministic (Taxi; toy domains Switches and Grabber). No statistical test
takes part in any decision. "Exact" here means model irrelevance: rows with the same
abstract state and action have the same reward, termination and next abstract state.

This file was started before any run. Section 1 (settings) and section 2 (predictions)
were written first; the results are added below them.

## 0. Words used

Sections 1 and 2 were written before the runs with older words and are kept as written:
"answer key" there is the simulator check, a "group" is an abstract-state-action pair, a
"conflict" is a ground state mismatch, "in scope" means Skolem-constant predicates,
"unfixable in scope" is "needs an other-object predicate", an "open (tie)" pair is
"undecided (non-singleton conflict set)", an "open (hidden)" pair is "undecided (mixed conflict set)", a "proven
pair" is a singleton conflict set and a "tie" is a non-singleton conflict set.

Renamed on 2026-12-07 (sections written before their runs keep the old names): one-suspect
mismatch = singleton conflict set; several-suspects mismatch (tie) = non-singleton conflict
set; mixed mismatch = mixed conflict set; other-object mismatch = missing-predicate
conflict; "ending" = termination; "variable" (a lifted DBN node such as at(P,Location)) =
predicate, and one grounding of it (at(p1,(5,6))) = ground atom; "log" (the learner's
recorded rows) = trajectories. "Variable" now means only a logical variable (P, X).

- **predicate**: a lifted DBN node, e.g. at(P,Location); **ground atom**: one grounding of
  it, e.g. at(p1,(5,6)).
- **trajectories**: the rows (ground state, action, result) the learner recorded in a round.
- **ground state**: the full state (all ground atoms).
- **abstract-state-action pair**: an abstract state x together with one action a.
- **result of a in s**: (reward, termination, abstract next state).
- **ground state mismatch**: two ground states s1, s2 with the same abstract state x whose
  results for action a differ.
- **simulator check**: the ground truth computed by setting every reachable ground state in
  the simulator. It is never used in a decision.
- **violating pair**: an abstract-state-action pair for which the simulator check finds a
  ground state mismatch among all reachable ground states.
- **detected pair**: an abstract-state-action pair for which the learner's trajectories contain a
  ground state mismatch. Detected pairs are a subset of the violating pairs.
- **reach**: detected pairs / violating pairs. **Visited**: share of violating pairs whose
  abstract state and action appear in the trajectories at all.
- **Skolem-constant predicate**: a predicate whose arguments are the operator's Skolem
  constants or fixed objects (at(P,L), at(taxi,L) for pickup(P)).
- **other-object predicate**: a predicate about any other object (at(Q,L)).
- Kinds of ground state mismatch. D_in: the Skolem-constant predicates that differ between
  s1 and s2; D_out: the other-object ground atoms that differ.
  - **singleton conflict set**: D_out empty, one predicate in D_in. That predicate is needed.
  - **non-singleton conflict set**: D_out empty, two or more in D_in. At least one is needed.
  - **mixed conflict set**: both non-empty. No conclusion.
  - **missing-predicate conflict**: D_in empty. No Skolem-constant predicate can fix the pair.
- Status of an abstract-state-action pair at the end: **fixed** (the added predicates
  separate every mismatch), **undecided (non-singleton conflict set)**, **undecided (mixed conflict set)**,
  **needs an other-object predicate**.
- **G**: the distinct (ground state, action) of the shared trajectories of a round, per operator.
  The same G is the denominator for every candidate.
- **abstraction share**: the share of G that lies in an unresolved abstract-state-action
  pair of the candidate: one that holds a non-singleton conflict set, a mixed conflict set or a missing-predicate conflict
  (the kept predicates do not separate it). Lower is better.
- **DBN share**: per kept target (each kept predicate's next value, the reward, termination)
  G is grouped by (the values of the target's parents in the candidate, action); a group is
  open if it holds a non-singleton conflict set, a mixed conflict set or a missing-predicate
  conflict on that target. The
  share is the union over targets of the pairs of G in open groups, over |G|. Lower is
  better.

## 1. Settings, fixed before the runs

- Rule: pair-level, over the full ground state. Support one (one observed difference is a
  conflict). Edge check on. Certification off. Round limit 10.
- A round trains a fresh Q-learner on the current best DBN's abstraction and logs every
  step: 100,000 environment steps for Taxi, 10,000 for the toy domains. The log is
  evaluated as a whole at the end of the round.
- Taxi: layout `eight`, failure rule on, intrinsic reward (step cost -0.1, 11 on
  completion), alpha 0.1, gamma 0.99, share of random actions 0.75 falling to 0.01 over
  2,000 episodes, an evaluation of 20 episodes every 20,000 steps with 0.01 random actions.
  Operators `pickup` and `drop`. 1, 2 and 3 passengers.
- Toy domains: step cost -1, failure rule on, alpha 0.1, gamma 0.99, 0.3 random actions,
  an evaluation of 20 greedy episodes every 2,000 steps. Switches: `turn_on`. Grabber:
  `get`, `put`.
- Seeds 3000 to 3009 (condition 1e: 3000 to 3004). Round r of seed s trains with the
  generator of `[s, r]`; the final training run uses `[s, 1000]`.
- Every collection runs with `PYTHONHASHSEED=0`, one run per process.
- Starting DBNs of the file condition: `Generate/dbn/taxi` (the existing files) and, for
  the toy domains, new weak starts in `Generate/dbn/switches` and `Generate/dbn/grabber`
  (the reward, the ending and the termination variable depend on that variable and the
  action only).
- After the loop a fresh learner is trained on the final abstraction for the same number
  of steps. "Final greedy return" is its last evaluation; "steps to reach it" is the first
  evaluation at least as good. An evaluation is 20 episodes, so the first evaluation with
  success 0.9 or more is reported beside it.
- Answer keys (`scripts/dynabs_exp1_key.py`, never used in a decision): true parents by
  changing one variable at a time over every state, and true violating groups over every
  in-scope step. If a key does not fit in memory the results of that setting are marked
  "no answer key".

Conditions:

| condition | start | ties | removal |
|---|---|---|---|
| 1a | the file's DBN | wait | off |
| 1b | LLM, 3 different DBNs (temperature 0.7, at most 6 calls) | wait | off |
| 1c | as 1b | LLM picks | off |
| 1d | as 1b | wait | on |
| 1e | the file's DBN with one edge the answer key marks as needed taken away, each such edge in turn; Taxi with 1 passenger, seeds 3000 to 3004 | wait | off |

Reference rows, no loop: the hand-written D-FOCI abstraction and the full state (Taxi).

### 1.0 The learner's actions in Switches (changed 2026-12-06, after the Llama 1b and 1d runs)

The key of an operator instance renames the operator's own objects to their roles, so
`turn_on(s1)`, `turn_on(s2)` and `turn_on(s3)` share one Q-table. Switches' actions name a
switch (`flip_s1`). Before this change the learner used the domain's actions, while the
log and the simulator check renamed them by role (`flip S`): in the key "unlocked, off"
one greedy action (`flip_s1`) cannot be right for all three instances, and every Switches
run of 1a, 1b and 1d ended with success 0 and return -50. Those runs are kept and marked
**action-lifting bug, superseded** (`superseded_action_lifting/` next to each `runs/`).

Since then, in Switches only (`Problem.lift_actions`, `reprel/dynabs/actions.py`), the
learner's actions are renamed by the same substitution as the key and the log: under
`turn_on(s1)`, `flip_s1` is `flip S`. The executor, planner and verifier are unchanged
(wrappers around the abstraction, the agent and the round's logger). Every logged step is
checked against the learner's update (same instance, key and action name); a difference
stops the run. Each Switches evaluation has 200 episodes (20 before).

**Assumption: operators do not need actions on other objects.** Under an instance the
learner is offered only the actions that name no object or only the operator's own
objects (`noop`, `flip S`, `dust S` under `turn_on(S)`; not `flip_s2` under
`turn_on(s1)`).

Ceiling: a locked switch never turns on, and `locked` is drawn with probability 0.3 per
switch, so at most 0.7^3 = 0.343 of the episodes can be solved. Switches success is also
reported as a share of that ceiling and on the solvable episodes only.

### 1.1 Ranking of candidate DBNs (changed 2026-12-06, before the local-model 1b to 1d runs)

With more than one candidate (1b, 1c, 1d) the candidates are ranked per operator on the
shared log of each round, after each candidate's update. The best candidate drives the
next round's learner, so the ranking changes the runs, not only the tables. Candidates are
compared in this order; each criterion only breaks ties of the one before; no weights
(`reprel/dynabs/score.py`, setting `scoring="shares"`):

1. abstraction share, lower first;
2. DBN share, lower first;
3. fewest kept variables;
4. fewest unsupported edges (edges the log gives no reason for: the target stays a
   function of the other parents without them), then fewest edges.

A one-suspect mismatch does not count in either share: the update adds its edge. The kind
of a mismatch depends on the two ground states only, so neither share can rise when a
variable or a parent is added.

The earlier ranking (`scoring="groups"`) counted unresolved abstract-state-action pairs,
then kept variables, then edges. That count grows when a candidate keeps more variables,
because one bad pair splits into several (Taxi pickup: 12 violating pairs, 36 with P's
destination kept, the same 5.5% of ground states), so it could rank a more correct
candidate lower; and it ignored the parent check. Records written under it name no
`scoring` in their settings; the tables mark them "old scoring". The gpt-oss checkpoint
runs (1b, Taxi with 1 passenger, seeds 3000 and 3001) are such runs.

The 1b check that trains the top two candidates on their own logs ranks them by the same
numbers, but each on its own log: the two shares there have different denominators (each
log has its own G).

Reported per candidate and round, for comparison only: both shares over raw rows instead
of distinct pairs, the number of unresolved abstract-state-action pairs (the earlier
criterion), and the known limit below.

Known limit: a mixed mismatch differs in a Skolem-constant variable and in another object.
Keeping that variable puts the two ground states in different abstract states, also when
the variable is not needed and the other object is the cause. Per candidate and round the
records count the groups (of the other kept variables and the action) whose only
mismatches are mixed, with no one-suspect mismatch for that variable, and that keeping it
leaves with no unresolved pair: groups that look resolved only this way.

1b, 1c and 1d wait for the endpoint, the model and the prompt text to be agreed.

### 1.2 Final-training schedule (from 2026-12-07)

New runs report their final training with the fitted schedule (`dynabs_exp1.py
--final-schedule fitted`, the default): the final training is run with the domain's
schedule (its rows are the stored final rows, its episodes counted), then again with the
same seeds and steps and exploration falling linearly from the domain's starting value to
0.01 by 80% of those episodes, then constant. The record's `final_training` is the fitted
one (`"schedule": "fitted"`), `final_training_domain_schedule` the other. The rounds keep
the domain's schedule. Runs recorded before keep their records; their fitted final
training is added beside them (`fitted/<run>.json`, `scripts/dynabs_exp1_fitted.py`) and
reported as "fitted". `--final-schedule domain` gives the earlier behaviour.

## 2. Predictions, written before the runs

1. With 1 passenger there are no unfixable and no open groups.
2. With 2 and 3 passengers the groups where another passenger matters are unfixable in
   scope, they equal the answer key's violating groups, and no edge is added for them.
3. 1c resolves ties in fewer rounds than 1b, with no more wrong edges.
4. 1d: harmful removals (removed edges the answer key marks as needed) = 0.
5. 1e: a proven pair restores the removed edge in every run, and no other edge is added.

Not predictions, noted before the runs from two trial runs on the toy domains (seed 3000,
outside the result folder): proven pairs do occur there, and Grabber's `get` showed groups
unfixable in scope (another item decides what a grab does). No prediction was made for the
toy domains.

## 2b. Predictions for 1b to 1d with local models, written before any generation call

Written 2026-12-06, before any call of step 4 of `NEXT_STEPS.md`. Three local models
(Ollama on this computer), one output folder each under `results/dynabs/exp1/llm/`:
`llama3.3:70b`, `qwen3:30b` (Qwen3-30B-A3B Thinking) and `gpt-oss:120b`. Same prompts for
every model; each model's max tokens, timeout and context length are in `NEXT_STEPS.md`
and are recorded in every `generation.json`. Answers are read strictly (only the final
answer; every EDGES line `Now x -> Next y` over known nodes; at least one edge); an
unreadable answer is retried at most twice, then the call fails.

Words used here, beyond section 0: a **needed edge** is an edge the simulator check marks
as needed; a **spurious edge** is an edge of a DBN that the simulator check does not mark
as needed; a **wrong edge** is a spurious edge the loop adds; an edge is **exposed** when
the run's log has a mismatch (one-suspect or several-suspects) with that edge's parent
among the suspects for that edge's target; a **readable call** is one whose first answer
is readable; a **failed call** is one with no readable answer after the two retries.

1. *Format.* `llama3.3:70b` and `gpt-oss:120b`: readable on the first try in at least
   90% of calls. `qwen3:30b`: at least one retry in some calls. At most one failed call
   per model and domain.
2. *Starting DBNs, against the simulator check.* Every model misses at least one needed
   edge, and has at least one spurious edge, in at least one operator.
3. *1b.* For every model: 0 wrong edges; at the end, every needed edge into a kept
   variable is present wherever the log exposed it; spurious edges of the start stay (the
   loop only adds).
4. *Other-object variables.* For every model, the pairs that need an other-object
   variable equal the violating pairs wherever reach is 1.
5. *1c.* Ties are settled in fewer rounds than in 1b, with no more wrong edges (section 2,
   prediction 3, for each model).
6. *1d.* Harmful removals = 0 (section 2, prediction 4, for each model), and at least one
   spurious edge is removed.
7. *Across models.* The models differ in starting quality (needed edges missing,
   spurious edges) and in final size (edges at the end), not in correctness (wrong edges,
   harmful removals, the pairs of prediction 4).

Not predictions, noted before this section from one probe call per model on the Taxi
`pickup` prompt (stored apart in `llm/probes/`, never used as a sample of any
generation): `llama3.3:70b` 149 s, readable, 14 edges; `qwen3:30b` with 16,384 max tokens
226 s, not in the format (`x -> y` without Now and Next); `gpt-oss:120b` 88 s, readable,
9 edges.

## 2c. Predictions for Claude Haiku 5.5, written before any call to it

Written 2026-12-06, before any Messages call to `claude-haiku-5-5`. Written after the
gpt-oss-120b and llama3.3-70b generations were seen (sections of their folders); no Haiku
answer was seen. Output folder `results/dynabs/exp1/llm/claude-haiku-5-5`. Same prompts,
same strict reader, same retries as section 2b. What differs, recorded in every
`generation.json` (`server`):

- called through the Anthropic API (official SDK), not on this computer; the key is read
  from the environment variable `ANTHROPIC_API_KEY`, set from a file outside the
  repository, and is never stored;
- no temperature is sent (Haiku 5.5 refuses a non-default one): calls differ by the API's
  default sampling, and 1c's pick is made the same way, not at temperature 0;
- no seed is sent (the API takes none): calls cannot be repeated exactly; the stored
  transcripts replay a run;
- adaptive thinking at effort `medium`, max tokens 16,000, timeout 600 s; the API returns
  a summary of the thinking (`reasoning.txt`) and no split of thinking and answer tokens.

1. *Format.* Readable on the first try in at least 90% [B] of calls; at most one failed
   call per domain; no refusal.
2. *Starting DBNs, against the simulator check.* Haiku misses at least one needed edge,
   and has at least one spurious edge, in at least one operator (as section 2b,
   prediction 2).
3. *Starting quality.* Fewer starts miss a needed edge (compared) than for llama3.3-70b
   (44 of 44), and at most as many as for gpt-oss-120b plus 10 [B] (15 of 45, so at most
   25 of the starts).
4. *1b to 1d.* Predictions 3 to 7 of section 2b hold for Haiku as for each local model.
5. *Cost and time.* The 9 generations cost under $1 [B] (usage in `call.json`, at
   $0.10 / $0.50 per million input / output tokens) and take under 60 s [B] per answer.

## 3. Results so far: conditions 1a and 1e, and the reference rows

All tables are in `tables.md` (written by `scripts/dynabs_exp1_analyse.py`), every number
per run in `summary.json`. 1a: 50 runs. 1e: 105 runs. Reference: 60 runs. No run failed and
none was stopped. 1b, 1c and 1d (Llama 3.3 70B) and 1g are in section 3.5.

### 3.1 Condition 1a (the file's DBN as the start)

| setting, operator | edges added (all correct) | violating pairs | detected pairs | reach | visited | pairs found to need an other-object predicate are exactly the violating pairs |
|---|---|---|---|---|---|---|
| Taxi 1 passenger, both | 0 | 0 | 0 | - | - | 10 of 10 |
| Taxi 2 passengers, `pickup` | 0 | 12 | 9 / 10.5 / 12 | 0.75 / 0.875 / 1 | 1 / 1 / 1 | 1 of 10 |
| Taxi 3 passengers, `pickup` | 0 | 12 | 12 / 12 / 12 | 1 / 1 / 1 | 1 / 1 / 1 | 10 of 10 |
| Switches, `turn_on` | 40 | 0 | 0 | - | - | 10 of 10 |
| Grabber, `get` | 90 | 16 | 5 / 10 / 12 | 0.31 / 0.625 / 0.75 | 1 / 1 / 1 | 0 of 10 |
| Grabber, `put` | 40 | 0 | 0 | - | - | 10 of 10 |

Numbers a / b / c are the smallest, the median and the largest over the 10 seeds. Every
detected pair was given the status "needs an other-object predicate", except one pair in one
2-passenger run that stayed "undecided (mixed conflict set)"; that pair is one of the 12 violating pairs.
No run marked a pair that the simulator check does not list. So where the loop missed a
violating pair, the trajectories held no ground state mismatch for it: every violating pair was
visited, but with one result only.

Example (Taxi, 2 passengers, seed 3000, `pickup` for p1). Abstract state: taxi at cell
(7,5), p1 at cell (0,0). Action: `pickup`. Ground state 1: p2 is also at (7,5); the action
picks up p2, the reward is -11.1 and the subtask fails. Ground state 2: p2 is at (0,7);
nothing is picked up, the reward is -0.1 and the subtask goes on. The two ground states
agree on every Skolem-constant predicate of `pickup(p1)` (also on the destination of p1), so
this is an missing-predicate conflict: the pair needs to know where p2 is.

Example (Grabber, seed 3000, `get`). Abstract state: the hand at x1, the item at x4, not
held. Action: `grab`. Ground state 1 (item i2): the other item i1 is already stored; the
grab takes nothing, reward -1, the subtask goes on. Ground state 2 (item i1): the other
item i2 lies at x1 under the hand; the grab takes i2, reward -11, the subtask fails.

Example of a repair (Switches, seed 3000, `turn_on`). The start keeps only on(S). Abstract
state: S is off. Action: flip S. For switch s1, which is not locked, the flip turns it on
(reward 9, the subtask ends). For s3, which is locked, nothing happens (reward -1). The loop
counted 111 singleton conflict sets naming locked(S) in those trajectories and added it for the reward,
termination and the next value of on(S). Not verified: the two full ground states of one of
those 111 were not printed (the stored examples keep one ground state per coded row).

Notes on 1a:

- **Taxi in 1a equals the D-FOCI reference by construction.** The file's DBN gives the
  hand-written kept set, no edge is added, and the final training run uses the same seeds.
  The success and return numbers are identical to the reference rows. For Taxi, 1a tests
  only that the loop adds nothing wrong.
- "First evaluation with success 0.9" is limited by the evaluation interval: 20,000 steps
  of a 100,000-step run for Taxi in 1a and 1e. It says little about learning speed. 1b to
  1d (and Experiment 2) evaluate every 5,000 steps; the toy domains already use 2,000.
- Switches: the final abstraction is exact (no violating pair), yet success is 0 and the
  return is -50 in every run. My reading, not verified: one table is shared over the
  switches while the actions name the ground switch.
- 3 passengers: the full simulator check fits (18 minutes, 2.8 GB, 1,686,960 entries for
  `pickup` and 871,200 for `drop`). `pickup` has 12 violating pairs of 1,320 (5.455% of
  ground states; 36 of 3,960 with every Skolem-constant predicate kept), `drop` has none.
  The 12 pairs are the same as in the stored check of the earlier experiment
  (`results/data_driven/e1/truth/truth.json`), which was used first and is kept as
  `keys_stored/taxi_p3_partial_from_stored.json`.

### 3.2 The simulator check with every Skolem-constant predicate kept

| setting, operator | abstract-state-action pairs | violating pairs | share of ground states in a violating pair |
|---|---|---|---|
| Taxi 2 passengers, `pickup`, every Skolem-constant predicate | 3,960 | 36 | 5.455% |
| Taxi 2 passengers, `pickup`, the loop's kept set | 1,320 | 12 | 5.455% |
| Grabber, `get`, every Skolem-constant predicate | 80 | 16 | 80% |
| Grabber, `get`, the loop's kept set | 80 | 16 | 80% |

Keeping every Skolem-constant predicate does not remove one violating ground state: the
share is the same as with the loop's kept set. In the Grabber example above no predicate
about the hand or the wanted item tells the two ground states apart; only the place of the
other item does.

### 3.3 Condition 1e (one needed edge taken away; Taxi, 1 passenger, 21 edges, 5 seeds each)

| target of the edge taken away | edges | runs | restored | exposed in round 0 by a singleton conflict set | by non-singleton conflict sets only | never exposed |
|---|---|---|---|---|---|---|
| compared (a kept predicate, the reward or termination) | 15 | 75 | 75 | 75 | 0 | 0 |
| not compared (the next value of a predicate that is not kept) | 6 | 30 | 0 | 0 | 0 | 30 |

Every restored edge came back in round 0, and no other edge was added in any run. The six
edges that were never restored go into in(P,taxi) for `pickup` (2 edges) and into at(P,L)
and delivered(P) for `drop` (4 edges). Those predicates are not kept by the operator's
abstraction, so their next value is never a target and no mismatch can name the edge.

Example. `pickup`, edge at(taxi,L) -> at(P,L) taken away: restored in 5 of 5 runs, because
at(P,L) is kept and its next value changes on the step that completes the pickup. Edge
at(taxi,L) -> in(P,taxi) taken away: restored in 0 of 5 runs, because in(P,taxi) is not
kept in `pickup`.

Two checks asked for:

- (a) Next values on the steps that end the subtask are compared; no step is left out.
- (b) The simulator check needs the two edges into in(P,taxi) for the DBN only (in(P,taxi)
  does depend on both), not for the kept set: no kept set has a violating pair without
  them. The same holds for the four `drop` edges. No single removal among the 21 changes
  the kept set.

All 75 restorations came from the check of a target's own parents (a singleton conflict set
on a predicate that is already kept), none from a mismatch that adds a new kept predicate.
The stored record holds the report after the repair, so "singleton conflict set" is read off the
change itself; later runs also store the report from before the repair.

### 3.4 Reference rows (Taxi, no loop)

| abstraction | passengers | final success (min / median / max) | runs that never reach 0.9 |
|---|---|---|---|
| hand-written D-FOCI | 1 / 2 / 3 | 1.0 / 0.9 / 0.825 (medians) | 0 / 3 / 6 |
| full ground state | 1 / 2 / 3 | 0.15 / 0.0 / 0.0 (medians) | 10 / 10 / 10 |

Within 100,000 steps the full ground state does not learn the task; the small abstraction
does for 1 passenger and gets worse with more passengers, where its violating pairs are.

### 3.5 Llama 3.3 70B: 1b, 1c, 1d, and 1g (the empty start)

50 runs per condition (Grabber, Switches, Taxi with 1, 2 and 3 passengers; seeds 3000 to
3009), no failure. 1b, 1c and 1d start from Llama's DBNs (`llm/llama3.3-70b/`), 1g from a
DBN without edges (`runs/1g_*`). The same settings, seeds and evaluation interval
otherwise. Tables: `llm/llama3.3-70b/compare.md` (per setting, per run, learning speed),
`edges.md` in both folders. Switches runs are those after the fix of section 1.0. ⚑:
includes Switches seeds 3002, 3005, 3008, whose generation has 2 distinct DBNs.

| setting | cond. | edges added | added wrong | removed | removed needed | spurious at end | missing at end | rounds | final success (min / median / max) |
|---|---|---|---|---|---|---|---|---|---|
| Grabber | 1b / 1c / 1d / 1g | 76 / 76 / 77 / 100 | 0 | - / - / 33 / - | 0 | 76 / 76 / 56 / 0 | 0 | 2 | 1 / 1 / 1 |
| Switches ⚑ | 1b / 1c / 1d / 1g | 27 / 27 / 27 / 30 | 0 | - / - / 20 / - | 0 | 20 / 20 / 0 / 0 | 0 | 2 | 0.3 / 0.35 / 0.375 |
| Taxi 1 p. | 1b / 1c / 1d / 1g | 96 / 96 / 100 / 130 | 0 | - / - / 28 / - | 0 | 69 / 69 / 42 / 0 | 0 | 2 | 0.95 / 1 / 1 |
| Taxi 2 p. | 1b / 1c / 1d / 1g | 96 / 96 / 100 / 130 | 0 | - / - / 20 / - | 0 | 69 / 69 / 46 / 0 | 0 | 2 | 0.8 / 0.9 / 1 |
| Taxi 3 p. | 1b / 1c / 1d / 1g | 96 / 98 / 100 / 130 | 0 / 1 / 0 / 0 | - / - / 20 / - | 0 | 69 / 69 / 46 / 0 | 0 | 2-3 | 0.55 / 0.775 / 1 |

"Missing at end" counts only edges between DBN predicates (Skolem-constant predicates): a
missing other-object predicate is not a DBN node and is not counted (section 7).

**Taxi success: the exploration schedule, not the abstraction.** Success counts an
episode only when every passenger is delivered. The final training's exploration decays
from 0.75 to 0.01 over 2,000 episodes, but its 100,000 steps hold about 700, 320 and 230
episodes with 1, 2 and 3 passengers. The 30 Taxi 1b final trainings were recomputed
(each equal to its record) and evaluated per subtask over 200 episodes per run, once with
the stored schedule and once, as a separate condition, with exploration reaching 0.01 by
80% of the run's own episodes ("fitted"). 1g is the same as 1b. Table:
`llm/llama3.3-70b/subtasks/summary.md`; script `scripts/dynabs_exp1_subtasks.py`.

| passengers | schedule | episode success (200 x 10 episodes) | pickup success per call | drop success per call | failed episodes (all timeouts) | final evaluation success, median |
|---|---|---|---|---|---|---|
| 1 | stored / fitted | 0.983 / 0.999 | 0.983 / 0.999 | 0.999 / 1.000 | 35 / 2 | 1.00 / 1.00 |
| 2 | stored / fitted | 0.910 / 0.998 | 0.958 / 0.999 | 0.996 / 1.000 | 180 / 4 | 0.90 / 1.00 |
| 3 | stored / fitted | 0.793 / 0.996 | 0.912 / 0.999 | 0.997 / 0.999 | 414 / 9 | 0.775 / 1.00 |

The stored 0.90 and 0.775 measure the exploration schedule, not the abstraction.

- **Success is the same in all four conditions, seed by seed** (50 of 50 per pair of
  conditions). The kept sets differ only by predicates that never change the learner's key
  (`in(P,taxi)` in `pickup`, `on(S)`, `held/stored` in `put`), so the final training is
  the same; the learning curves of the final training are identical.
- **1d against 1b.** No removed edge is needed (0 of 121 removals). 1d removes some of the
  start's spurious edges, not all: Taxi 69 to 42-46, Grabber 76 to 56, Switches 20 to 0.
- **1g** adds more edges (it starts from none) and ends with no spurious edge. It needs no
  more rounds than 1b.
- **Round 0 is the one place the start could matter.** Taxi: success 0 in round 0 in every
  condition. Round 0 trains on each operator's first candidate, and none of Llama's first
  candidates has an edge from a predicate into the reward or termination, so their kept set
  is empty, as 1g's: round 0's trajectories of 1b and 1g are the same (`coverage_1b.md`,
  `../../coverage_1g.md`). Grabber: 0 in round 0 in every condition. Switches: 1b and 1d
  are at the ceiling in round 0 (mean 0.33 to 0.35), 1g is not (0.17 to 0.28; 5 of 10
  runs at 0); one more round removes the difference.
- **1c.** One run of 50 met a non-singleton conflict set (Taxi, 3 passengers, seed 3000; 6 calls
  to Llama, all readable). In round 0 `pickup` had a mismatch on the reward and on the
  termination in which `at(P,Location)` and `dest(P,Location)` changed together. Llama picked
  `at(P,Location) -> reward` (correct) and `dest(P,Location) -> terminated` (wrong). In
  round 1 the data named `at(P,Location)` alone for termination, and the wrong pick was
  replaced (rule below). Same final DBN, same 3 rounds and same success as 1b.
- **How a pick is kept or dropped** (`reprel/dynabs/update.py`). A pick is stored with
  status `unconfirmed` (class `Pick`, line 108). When later data adds an edge into the same
  target from another candidate of the same tie, the pick's edge is removed and the change
  is recorded as `replace` with basis `tie_data` (`decide`, inner `add`, lines 199-210):
  that is the written rule that drops a pick. `confirm_picks` (lines 338-370, called by
  `loop.feed`) marks a pick `confirmed` when, without its edge, the rows name the picked
  predicate alone. No rule drops a pick that the data never tests: it stays in the DBN as
  `unconfirmed`. In the one run, the reward pick ended `unconfirmed` and the termination pick
  `replaced`.

**Taxi, 3 passengers, `pickup`: groups that need an other-object predicate.** The same in
1b, 1c, 1d and 1g (the final trajectories are the same, as the kept sets give the same keys): 12
(abstract state, action) groups per run are "unfixable in scope" (every pair with two
outcomes needs an other-object predicate), 0 groups "open (hidden)" (mixed conflict sets only), 120 in
the 10 runs. Pairs over the 10 runs: 2,047 missing-predicate conflicts, 4,099 mixed conflict sets, 0
singleton, 0 non-singleton conflict sets. The simulator check's violating groups: 12 per run, all
12 detected, and equal to the unfixable groups in 10 of 10 runs. 1g success on seeds 3000
to 3009: 0.9, 0.95, 0.7, 1.0, 0.7, 0.65, 0.85, 0.85, 0.65, 0.55 (the same as 1b). With 2
passengers, seed 3008 has reach 1 but 11 unfixable groups and 1 group with mixed conflict sets only, so the
two lists differ there (all four conditions).

**What the simulator check can grade.** It steps the simulator from every ground state, so
it grades the kept set's groups whatever causes a violation, another passenger included
(the 12 violating groups above). Its true parents are computed over the DBN's nodes only,
and the node set has no node about another object (`reprel/dynabs/model.py`, `restrict`).
So it cannot name a missing other-object edge, and "missing 0" says nothing about one.

**Coverage per round** (`coverage_1b.md`, `../../coverage_1g.md`; written by
`scripts/dynabs_exp1_coverage.py`). One learner per round, trained on the round's best
DBN. Round 0, 1b, min / median / max over the 10 seeds:

| setting, operator | steps | training episodes | rows in scope | distinct ground states | distinct (ground state, action) | edges added | first pair with a singleton conflict set of an added edge (step) |
|---|---|---|---|---|---|---|---|
| Grabber `get` | 10,025 | 197 | 8,859 | 115 | 425 | 50 | 6 / 99 / 337 |
| Grabber `put` | 10,025 | 197 | 1,164 | 50 | 169 | 26 | 20 / 37 / 149 |
| Switches `turn_on` | 10,029 | 291 | 10,029 | 110 | 279 | 27 | 50 / 102 / 252 |
| Taxi 1 p. `pickup` | 100,611 | 103 | 79,204 | 658 | 3,878 | 46 | 95 / 4,811 / 21,765 |
| Taxi 1 p. `drop` | 100,611 | 103 | 21,181 | 219 | 1,290 | 50 | 1,222 / 17,621 / 37,101 |
| Taxi 2 p. `pickup` | 100,399 | 100 | 62,966 | 2,829 | 13,612 | 46 | 79 / 3,539 / 49,592 |
| Taxi 2 p. `drop` | 100,399 | 100 | 37,981 | 1,920 | 9,219 | 50 | 843 / 11,432 / 54,186 |
| Taxi 3 p. `pickup` | 100,000 | 100 | 51,136 | 3,141 | 13,938 | 44 | 43 / 2,208 / 75,344 |
| Taxi 3 p. `drop` | 100,000 | 100 | 48,864 | 3,013 | 14,031 | 50 | 368 / 15,334 / 98,319 |

The step is that of the later row of the earliest pair in the round's trajectories that shows the
edge with a singleton conflict set: two rows with the same action and the same out-of-scope part that
differ in the parent only, with different target values
(`scripts/dynabs_dbn_story.py`, `pair_for`). Every edge added in 1b and 1g has such a pair,
the edge-check additions included. (An earlier version of this table searched the model
test's evidence under the DBN of the time and reported the edge-check additions as having
no pair; that was wrong.) The stored step of an edge change is the end of the trajectories, as
decisions are made on all of them. Single values are medians. Later rounds add no edge
except Taxi 3 p. seed 3000 (round 1, `pickup`: 2 edges, first pair with a singleton conflict set at step
31,129). The latest first pair, 98,319 of 100,000 steps (Taxi 3 p. `drop`), is close to the
budget.

## 3b. Step-budget sweep: settings and predictions, written before the runs

Settings. 1b (Llama 3.3 70B starts, stored generations, no new LLM call) and 1g (empty
start) on Taxi with 2 and 3 passengers and on Grabber; 2,000, 5,000, 10,000, 25,000 and
100,000 steps per round's learner; seeds 3000 to 3004; the final training always 100,000
steps, so success is comparable across budgets (Grabber's runs of section 3 used 10,000
for both). Everything else as 1b and 1g. Records in `sweep/steps_<n>/`; jobs in
`sweep/jobs.txt`. Reported per budget: missing edges at the end, ties seen and left open,
rounds, mismatch pairs by kind, the step of each added edge's first one-suspect pair, the
exploration rate at the end of each round and the episodes per round.

Predictions.

1. *At 100,000 steps the sweep repeats section 3*: 0 missing edges, no tie left open, the
   same success as the 10-seed runs on the same seeds (Taxi); Grabber success 1.
2. *The data alone stops deciding first on Taxi with 3 passengers, between 5,000 and
   10,000 steps*: below that, some needed edge has no one-suspect pair in the round's log
   in at least one of the 5 runs (coverage table: first one-suspect steps reach 75,000 to
   98,000 for single edges, medians 2,000 to 15,000), so missing edges at the end rise.
3. *Grabber is decided by 2,000 steps* (first one-suspect pairs within 713 steps in
   every 1g run of section 3).
4. *Where the data stops deciding, 1b misses fewer edges than 1g only where Llama's start
   holds the edge*; since every final 1b Taxi start keeps no variable (section 3), 1b and
   1g give the same logs in round 0 and the LLM start does not help on Taxi at any budget.
5. *Ties seen rise as the budget falls*, and more are left open at the end.

### 3b results (150 runs, no failure; tables `sweep/summary.md`, script `scripts/dynabs_exp1_sweep.py`)

Totals over the 5 seeds per row; Grabber is decided at every budget (0 missing, 0 ties,
2 rounds, success 1) and is left out. Success is the median of the final training
(100,000 steps) with the domain's schedule / with the fitted schedule (`fitted/`, the
fitted final training run afterwards on each record by `scripts/dynabs_exp1_fitted.py`).

| setting | steps per round | missing at end, 1b / 1g (runs with any) | ties seen / left open | rounds, median | episodes per round, median | exploration at a round's end | success 1b = 1g: domain / fitted |
|---|---|---|---|---|---|---|---|
| Taxi 2 p. | 2,000 | 26 / 26 (5 / 5) | 0 / 0 | 3 | 2 | 0.75 | 0 / 0 |
| | 5,000 | 18 / 20 (4 / 5) | 0 / 0 | 2 | 5 | 0.75 | 0 / 0 |
| | 10,000 | 8 / 8 (2 / 2) | 6 / 4 | 3 | 10-11 | 0.75 | 0.8 / 1 |
| | 25,000 | 2 / 2 (1 / 1) | 6 / 2 | 2 | 25-27 | 0.74 | 0.8 / 1 |
| | 100,000 | 0 / 0 | 0 / 0 | 2 | 101, 307 | 0.71, 0.64 | 0.95 / 1 |
| Taxi 3 p. | 2,000 | 26 / 28 (5 / 5) | 0 / 0 | 2-3 | 2 | 0.75 | 0 / 0 |
| | 5,000 | 22 / 22 (5 / 5) | 2 / 2 | 3 | 5 | 0.75 | 0 / 0 |
| | 10,000 | 17 / 18 (5 / 5) | 2 / 0 | 2 | 10 | 0.75 | 0 / 0 |
| | 25,000 | 4 / 4 (2 / 2) | 4 / 2 | 3 | 25-27 | 0.74 | 0.7 / 1 |
| | 100,000 | 0 / 0 | 2 (1g) / 0 | 2 | 100, 221, 218 | 0.71, 0.67, 0.67 | 0.9 / 1 |

- **The data alone stops deciding on Taxi below 100,000 steps per round**: missing edges
  appear at 25,000 (Taxi 2 p.: 1 run of 5; 3 p.: 2 of 5) and grow as the budget falls;
  at 10,000 every 3-passenger run misses edges and success is 0. The first pair with a
  singleton conflict set for an added edge comes as late as step 98,319 at 100,000 (Taxi 3 p.), so a shorter
  round cuts off edges the loop only learns late.
- **The rounds are random walks below 100,000 steps.** A Taxi round of 25,000 steps or
  less has 2 to 27 episodes and ends at exploration 0.74 to 0.75: the domain's schedule
  (0.75 to 0.01 over 2,000 episodes) has barely started.
- **The LLM start helps only in seed 3002 (generation 2), by 1 or 2 edges** (Taxi 2 p.
  5,000; 3 p. 2,000 and 10,000): its `pickup` start links `at(P,Location)`,
  `in(P,taxi)` and `at(taxi,Location)`, so once one is kept the others come with their
  parents. Every other 1b run misses as many edges as 1g.
- **At 100,000 steps the sweep repeats section 3 exactly** (the 30 Taxi and Grabber runs
  equal the earlier runs of the same seeds, DBNs and evaluations).
- **The fitted schedule gives success 1 wherever no edge is missing at 25,000 or more.**
- The first attempt at the fitted final training failed for all 75 1g runs (the script built
  their DBNs over the LLM's node set; 1g uses the full one). Fixed and rerun; the failed
  attempts are in `sweep/fitted_stdout.txt` and `sweep/fitted_failed_attempt1.txt`.

Predictions (3b): 1 holds. 2 is wrong: the data stops deciding at a higher budget (between
25,000 and 100,000, for both Taxi settings), not between 5,000 and 10,000, though Taxi 3 p.
does degrade first. 3 holds. 4 is wrong in one generation (seed 3002, above) and holds in
the others. 5 is wrong: no tie at 2,000 steps; ties appear at 5,000 to 25,000 (at most 6
per 5 runs) and are mostly met by later data.

## 3c. Sweep follow-ups: settings and predictions, written before the runs

Taxi 2 and 3 passengers, 10,000 and 25,000 steps per round, seeds 3000 to 3004, final
training 100,000 steps with the fitted schedule (README 1.2). Records under
`followups/<condition>/steps_<n>/`; compared with the sweep's runs (section 3b) at the
same budgets.

1. *patience3* (new condition, 1b and 1g): the run stops after 3 rounds in a row without an
   edge change, at most 10 rounds (`--patience 3`); otherwise as 3b. Reported next to the
   sweep's rule (stop at the first round without change): missing edges, rounds, and the
   size of the last round's log (rows and distinct (ground state, action) pairs; each
   round has a new log of the same length, so the log does not grow).
2. *round0_largest* (1b, label (a)): round 0 trains, per operator, the candidate whose DBN
   keeps the most variables (`--round0 largest_kept`). Of the stored Taxi generations,
   only `pickup` differs from 1b: generation 0 has one candidate keeping
   `delivered(P)`, generation 2 two keeping `at(P,Location)`, `at(taxi,Location)`,
   `delivered(P)`, `in(P,taxi)`; generation 1 keeps nothing.
   *rewardparent* (1b, label (a)+(b)): new Llama generations (3, strict reading) from a
   prompt variant that requires every operator's DBN to give the reward and the ending at
   least one parent, then as (a). Missing edges per run, against 1g.
3. *1c* at 10,000 and 25,000 steps: ties seen, LLM picks right / wrong (answer key), picks
   confirmed / replaced / left unconfirmed, rounds.
4. *Reference rows, fitted*: the hand-written D-FOCI and the full ground state, Taxi 1 to
   3 passengers, seeds 3000 to 3009, retrained with the fitted schedule
   (`reference_fitted/`).

Predictions.

1. More rounds (3 to 10) and fewer missing edges: each extra round is a new random-walk
   log, so more one-suspect pairs are seen. 25,000 steps: 0 missing in every run;
   10,000: Taxi 2 p. at most 2 missing in total (from 8), Taxi 3 p. at most 8 (from 17).
   The last log has the same size as with the sweep's rule.
2. (a): seeds 3001 and 3004 (generation 1) are identical to 1b. Seed 3002 misses fewer
   edges than 1g at both budgets (its round 0 trains on `at(P,Location)` and
   `at(taxi,Location)`); seeds 3000 and 3003 (`delivered(P)` only, which never changes in
   `pickup`'s scope) miss as many as 1g, within 1. (a)+(b): every generation keeps a
   variable in round 0, so most runs (at least 7 of 10 per budget) miss fewer edges than
   1g. Llama follows the new requirement in every readable answer.
3. 1c meets ties in the runs where 1b met them (3b, ties seen in 5 runs: Taxi 2 p. 6 at
   10,000 and 6 at 25,000; Taxi 3 p. 2 and 4); Llama picks right in
   more than half of its picks; wrong picks are replaced by data in a later round, none
   is left unconfirmed at 25,000; the same rounds as 1b within 1.
4. Fitted: the hand-written D-FOCI reaches 1.0 median for 1 to 3 passengers; the full
   ground state stays far below (median under 0.5), since the table is too large for
   100,000 steps whatever the schedule.

### 3c results, part 1: patience 3, round-0 choice (a), reference rows (65 + 60 runs, no failure)

Tables: `followups/summary.md` (script `scripts/dynabs_exp1_followups.py`) and
`followups/patience3/detail.md` (script `scripts/dynabs_exp1_patience_detail.py`). The 1c
and (b) tables follow in part 2.

**Units.** The "missing at end" column of `followups/summary.md` table 1 is a total over the
5 seeds. Per run:

| setting | steps per round | stop at the first quiet round: mean / max per run (1b; 1g) | patience 3, cap 10: mean / max per run (1b; 1g) |
|---|---|---|---|
| Taxi 2 p. | 10,000 | 1.6 / 4; 1.6 / 4 | 0 / 0; 0 / 0 |
| Taxi 2 p. | 25,000 | 0.4 / 2; 0.4 / 2 | 0 / 0; 0 / 0 |
| Taxi 3 p. | 10,000 | 3.4 / 4; 3.6 / 4 | 2.0 / 4; 2.4 / 4 |
| Taxi 3 p. | 25,000 | 0.8 / 2; 0.8 / 2 | 0.4 / 2; 0.4 / 2 |

**Cap of 10 rounds.** Two runs of 40 hit it: Taxi 3 passengers, 10,000 steps, seed 3004,
1b and 1g. Both end with no missing edge and success 1.0.
- Per-run rounds, environment steps and success: `patience3/detail.md` table 2.
- Environment steps (all rounds plus the 100,000-step final training): 140,000 to 200,313
  at 10,000 steps per round, and 200,804 to 302,177 at 25,000.
- Success with the fitted schedule: 1.0 or 0.95 in every run with no missing edge. It is
  0.0 in every run with a missing edge, except 1b seed 3002 at 3 passengers, 10,000 steps
  (2 missing, success 1.0).

**Taxi 3 passengers at 10,000 steps: why edges stay missing.** The question was whether the
trajectories held the edges' singleton conflict sets at all.
- **No trajectories held one.** In the 8 runs that still miss edges, no edge's singleton conflict set
  appeared in any round's trajectories. The missing edges are `at(P,Location)` -> reward /
  termination / `in(P,taxi)` of `pickup`, and `dest(P,Location)` -> reward / termination
  of `drop`.
- **The operators do complete.** Every round's trajectories hold 7 to 19 completed `pickup`s, and
  0 to 15 completed `drop`s.
- **No completion is matched** by a row equal in every other in-scope predicate with a
  different value of `at(P,Location)` (or `dest`).
- **Later rounds mostly revisit the same states.** Round 0 brings 900 to 1,800 new (ground
  state, action) pairs per operator. The last round brings 19 to 729, and once 0.

So the extra rounds of patience 3 add little new coverage, and the needed pair never comes.
Waiting longer does not help these runs; what is missing is variety in the states visited.

**Round-0 choice (a).** Dropped from further runs (user decision, 2026-12-07). The prompt
variant (b) runs with round 0 = the first candidate, the loop's default.

### 3c results, part 2: 1c at 10,000 and 25,000 steps (20 runs, no failure)

Table: `followups/summary.md` section 3. Ties are non-singleton conflict sets. Picks are
those of the final candidates.

| setting | steps per round | non-singleton conflict sets seen / left open | picks right / wrong | confirmed / replaced / unconfirmed | tie-break calls | missing at end: 1c / 1b |
|---|---|---|---|---|---|---|
| Taxi 2 p. | 10,000 | 6 / 0 | 3 / 3 | 0 / 0 / 6 | 18 | 3 / 8 |
| Taxi 3 p. | 10,000 | 2 / 0 | 1 / 1 | 0 / 0 / 2 | 6 | 16 / 17 |
| Taxi 2 p. | 25,000 | 6 / 0 | 3 / 3 | 0 / 3 / 3 | 18 | 0 / 2 |
| Taxi 3 p. | 25,000 | 4 / 0 | 2 / 2 | 0 / 2 / 2 | 12 | 0 / 4 |

- **The picks are always the same.** 9 of the 20 runs meet a tie: seeds 3000, 3003 and
  3004 at Taxi 2 p. (both budgets), 3003 at Taxi 3 p. 10,000, and 3001 and 3003 at Taxi 3 p.
  25,000. The other 11 make no tie-break call and end with 1b's DBN under the same rule
  (also README 3i). Every tie is `pickup`'s {`at(P,Location)`, `dest(P,Location)`}. In every
  run that meets one, Llama picks `at(P,Location)` for the reward (right) and
  `dest(P,Location)` for the termination (wrong).
- **What the data do with them.**
  - At 25,000 steps every wrong pick is replaced by the data in a later round (5 of 5).
  - At 10,000 steps none is (4 left unconfirmed).
  - No right pick is ever confirmed: its singleton conflict set never comes (3c results,
    part 1).
- **Missing edges.** 1c misses fewer than 1b at the same budget in every row: 19 against 31
  in all. Its picks fill in parents that 1b waits on. None of the 40 tie-break answers
  was unreadable.

**Prediction 3:**
- *Meets the non-singleton conflict sets where 1b did:* **held** (6, 2, 6, 4, as 1b).
- *Right in more than half of the picks:* **failed** (9 of 18, exactly half).
- *Wrong picks replaced later, none left unconfirmed at 25,000:* **partly held.** Every
  wrong pick at 25,000 was replaced, but 5 right picks are left unconfirmed, and at 10,000
  no pick was replaced.
- *Rounds within 1 of 1b:* **held in 18 of 20 runs.** The exceptions are Taxi 2 p.,
  10,000 steps, seeds 3000 and 3004: 4 rounds against 2.

## 3d. Fitted schedule in every round: settings and predictions, written before the runs

Taxi is deterministic. Condition **1g, fitted rounds** (`followups/fitted_rounds/`): 1g
(empty start, no LLM call), Taxi with 2 and 3 passengers, seeds 3000 to 3009, 100,000 steps
per round and for the final training, everything else as 1g of section 3.5, except that
every round's learner uses the fitted schedule (`--round-schedule fitted`,
`Settings.round_schedule`). A round is first trained with the domain's schedule on the
same seeds, nothing logged, only to count its episodes; the logged learner is then trained
with exploration falling from 0.75 to 0.01 by 80% of that count (the definition of the
fitted final training, README 1.2; `reprel/dynabs/fitted.py`). The counting run is not
logged and decides nothing, but it does cost environment steps: a fitted round uses
200,000 steps, not 100,000. The final training is as before (domain, then fitted).

Reported: the last round's success next to the fitted final training's (per run), rounds,
missing edges at the end (against the simulator check), and the learning curves with all
three conditions on the fitted schedule (`figs/round_learner_curves_fitted`).

Predictions.

1. *Round 0 sees less.* Round 0 trains on the empty abstraction, so its learner cannot
   learn anything useful. Exploration reaches 0.01 after about 80 of about 100
   episodes, and the log after that repeats one action. Round 0 adds fewer edges than in
   1g (section 3.5) in at least 7 of 10 runs per setting.
2. *More rounds, few or no missing edges at the end.* The rounds after round 0 train on
   a partly correct abstraction and reach the states that matter. Median rounds 3 (1g:
   2); missing edges at the end 0 in at least 8 of 10 runs with 2 passengers and at least
   6 of 10 with 3.
3. *The last round matches the final training.* In every run with 0 missing edges, the
   last round's success is at least 0.95, and it equals the fitted final training's
   success (20-episode evaluation) in at least 8 of 10 runs per setting.
4. *Curves.* With all three on the fitted schedule, the loop's last round ends at the
   hand-written D-FOCI's level (median 1.0), and the full ground state stays below 0.5.

### 3d results (20 runs, no failure; `round_learner/fitted_rounds.csv`, script `scripts/dynabs_exp1_round_learner.py`)

Runs made at commits 4ec2eec and 2123a56 (the second only adds tie rules that are off
by default). In all 20 runs the final DBN is the same as 1g's with domain-schedule
rounds, with 0 missing and 0 wrong edges.

| setting | rounds (1g, domain rounds) | last round's success | final training, fitted | final training, domain | environment steps: recorded rounds + counting runs |
|---|---|---|---|---|---|
| Taxi 2 p. | 3 in 8 runs, 2 in 2 (2 in all) | 1.0 in 10 of 10 | 1.0 in 9, 0.95 in 1 | median 0.90 | 600,000 in 8 runs, 400,000 in 2 |
| Taxi 3 p. | 3 in 10 (3 in 1, 2 in 9) | 1.0 in 10 of 10 | 1.0 in 10 | median 0.775 | 600,000 in 10 runs |

- **The last round's learner is as good as the fitted final training** (equal in 19 of
  20 runs; in the other the last round has 1.0 and the final training 0.95). With fitted
  rounds the separate final training adds nothing; total samples are rounds x 100,000
  recorded steps plus as many again for the counting runs.
- **One more round.** Round 0 makes fewer edge changes than 1g's (6 to 10 against 9 to
  13, in 18 of 20 runs), so 18 runs need a third round; it finds what round 0 missed.
- Curves: `figs/round_learner_curves_fitted` (all three fitted) and
  `figs/round_learner_curves` (all three on the domain's schedule).

Predictions (3d): 1 holds (fewer round-0 changes in 8 of 10 runs with 2 passengers and
10 of 10 with 3). 2 holds (median 3 rounds; 0 missing edges in 20 of 20). 3 holds (1.0 in
every run; equal to the fitted final training in 9 of 10 and 10 of 10). 4 holds (loop
median 1.0 at the end; full ground state median at most 0.025).

## 3e. Office and Box World: checks, settings and predictions, written before the runs

Domains ported from `feature/office-verification` (commit d64ce3f). Both are deterministic,
and neither has an action that names an object, so the default action rule applies (no
lifting of actions by role).

**Office.** The task is "deliver mail and coffee" (`deliver_both`), with 300-step episodes.
The answer key is `keys/office.json`.

**Box World.** 6 x 6 grid, two locks (approved).
- *Fixed colours: a labelled stopgap.* `BoxWorldConfig.fixed_colours=True` keeps the chain's
  colours the same in every episode: the free key and the first lock are red, the second
  key and lock are green. The layout is still drawn per episode. The lifted values name
  objects (`key_red`), so drawn colours would change the variables' meaning from episode
  to episode.
- *The proper fix: lifting by role*, as in Switches. For example, the key that opens this
  box's lock, or the content of the box this key opens. The variables would then name roles,
  not colours. This needs:
  1. role bindings defined by relations (`color`, `inside`) in the node sets and in the
     row coding;
  2. a colour-invariant enumeration for the simulator check: states equal up to a
     renaming of colours count once;
  3. prompt text naming the roles;
  4. tests.

  Estimate: about 400 to 600 lines and 2 working days, plus the key's rerun.
- *Three locks (not built).* Enumerated states: 2,998,008 on 6 x 6 (enumeration alone
  110 s) and 30,030,954 on 7 x 7 (878 s). Two locks on 6 x 6 have 380,074 states.
  Six by six is 7.9 times the two-lock states. The simulator check's time and memory are
  roughly proportional to the number of states, so the two-lock check's figures (added when
  it finishes) times 7.9 give the estimate. Script: `boxworld_ties/three_lock_count.py`.

**Box World ties (check before any run; `boxworld_ties/tie_groups.md`).** This uses one
diagnostic round: 1g, seed 3000, 100,000 steps, kept as `boxworld_ties/diagnostic_log`. It is
not a 1g result.
- *Functions of each other: yes, in one direction.* Every sensor variable (`neighbor`,
  `direction`, `agent-at`) is a function of the position variables (`at(...)`) in every
  row of the log.
- *Never splits: no, not literally.* Every tie group has pairs of rows that differ in some
  of its suspects but not all.
- *No pair names one suspect.* Across all 100,000 rows:
  - no variable ever changes alone with a change of reward;
  - every pair of rows with different rewards differs in at least 3 variables.
  - The reward follows "the agent steps onto the key" (or the lock). That is a joint
    function of the agent's and the object's cells, carried again by the sensors. No
    single variable can change it while the others stay fixed.

  So under "wait" the ties stay open whatever the log's length: a property of the domain,
  not of the budget.

**Tie rules (labelled conditions; `--tie-break`, commit 2123a56).**
- (i) `persist2`: add every suspect of a tie also seen in an earlier round.
- (ii) `coarsest`: add the suspect with the fewest distinct values in the round's log;
  equal ones are decided by name.
- (iii) `1c`: the LLM picks one suspect (strict reading); picks are labelled and later
  confirmed or replaced by the data.

**Settings of the runs.**
- Seeds 3000-3009; Llama generation = seed % 3.
- Final training: 100,000 steps, fitted schedule (section 1.2).
- Steps per round: 100,000.
- Office: 1b (Llama start, prompts `Generate/prompts/exp1_rewardparent`) vs 1g (empty
  start), with the loop's default rule (stop at the first quiet round).
- Box World: 1b + (i), 1b + (ii) and 1c share the Llama start; 1g + (i) and 1g + (ii) are
  the empty-start references.
  - Every Box World run uses patience 3 with a cap of 10 rounds. Rule (i) needs a second
    round in which the tie is seen again, and the default rule stops at the first quiet
    round.
- The new prompts (Office, Box World) are written in the style of Taxi's. Each operator
  file ends with the Taxi variant's requirement line: the reward and the termination must
  each have a state-variable parent. Three generations per domain.
- Graded against the simulator check: missing, wrong and spurious edges. Also reported:
  the spurious-edge audit (which start edges stay, which the loop removes), the coverage
  table, kept variables, Q-table size (abstract states seen x actions), success with the
  fitted schedule, and steps to 0.9 of the final success.

**Predictions.**
1. *Generations.* Fewer than 3 calls per operator per generation on average in both domains,
   and at most 1 unreadable answer per domain. Every readable Office answer gives the
   reward and termination a state-variable parent. In Box World at least one answer gives
   only `own`/`open` parents, which the data cannot confirm before completion.
2. *Office, 1g.* No missing edge at the end in at least 8 of 10 runs; no wrong edge;
   no spurious edge.
3. *Office, 1b.* The same missing edges as 1g, run by run, in at least 8 of 10 runs. At least
   one spurious edge at the end in at least 5 of 10 runs (start edges stay).
   Median success with the fitted schedule at least 0.9 for both.
4. *Box World, the simulator check.* Few needed edges for the reward and the termination
   among the co-varying variables: a needed edge needs two legal states that differ in that
   variable alone, and the positions and the sensors rarely do. So "missing" stays near 0
   under every rule and the rules differ mostly in spurious edges.
5. *Box World, kept variables and Q-table size.* (i) keeps the most variables and has the
   largest Q-table; (ii) the fewest. (ii) adds a sensor variable (`neighbor` or `direction`:
   at most 9 values, against 36 for a cell).
6. *Box World, success.* Median success with the fitted schedule at least 0.8 under every
   rule. (ii) reaches 0.9 of its final success in the fewest steps, and (i) in the most.
7. *1c.* At least half of the LLM's picks are sensor variables. At least 80% of picks stay
   unconfirmed at the end, since the data never split the ties (see the check above).

### 3e results, part 1: Office 1g (10 runs, no failure; `office/runs`, diagnosis `office/diagnosis.txt`)

**Result.** All 10 runs are identical:
- 2 rounds, then the stop rule;
- both operators keep only `at(agent,Location)`;
- 7 missing edges, 0 wrong, 0 spurious;
- success 0.0 with the fitted schedule.

Prediction 2 (no missing edge in at least 8 of 10 runs) **failed**. Office 1b is on hold
(user decision, 2026-12-07).

**Why (diagnosis of 1g seed 3000, round 1; script `office/diagnosis.py`).**
- **The item predicate only names the item.** `at(X,Location)` has two values:
  the mail's cell, or the coffee's two cells. Items never move, so it changes only when the
  operator's item changes.
- **So every pair is a mixed conflict set.** Changing the item also changes the other
  items' ground atoms (the out-of-scope part). All 578 pairs of `pickup` trajectory rows
  with different rewards that differ only in `at(X,Location)` among the in-scope predicates
  have different out-of-scope parts. None is a singleton conflict set, so the update never
  adds the edge.
- **Ignoring the other items' fixed positions does not help.** Leaving out `at(Q,...)`,
  1 pair of the 578 has equal out-of-scope parts: the other items' `with` and `delivered`
  ground atoms differ as well.
- **`deliver`'s needed edges cannot be seen.** Its rows hold no pair with different
  rewards at all. The office is fixed, so `at(agent,Location)` alone separates the outcomes,
  and `at(X,Location)` and `delivered(X)` never vary within an execution.
- **Why success is 0.** With `at(agent,Location)` alone the learner cannot tell `pickup(mail)`
  from `pickup(coffee)`: one Q-table serves both items.

**A structural limitation of the singleton rule.** An object-identity predicate (here
`at(X,Location)`: the item's cell names the item) is constant within an execution and
changes only between executions for different objects. Every such change carries the other
objects' ground atoms with it, so every conflict on it is a mixed conflict set and never a
singleton conflict set. The loop can therefore never add such a predicate from data, however
long the trajectories. Box World's ties are a related case: there the needed predicates
never change without other in-scope predicates changing with them.

### 3e: Office 1b, 1d and 1g+static: settings and predictions, written before the runs

- **Office 1b and 1d.** Seeds 3000-3009, as 1g. Llama start from the three Office generations
  of `llm/llama3.3-70b-rewardparent` (generation = seed % 3). Default loop rule; 100,000 steps
  per round; fitted final training of 100,000 steps. 1d is 1b with edge removal.
- **1g+static** (commit 63b6fe4, flagged condition, run after 1b/1d; 1g is unchanged): as
  1g, but the static predicates of the operator's own arguments start as parents of the
  reward and the termination. Static means that no add or delete effect of any operator of
  the domain description can match the predicate (`static_role_nodes`). In Office that is
  `at(X,Location)` for `pickup` and `deliver`.
- **Reported per run:**
  - whether the start holds `at(X,Location)` -> reward and -> termination;
  - whether those edges are in the final DBN (1b, 1d);
  - success, return and rounds;
  - missing, wrong and spurious edges against the answer key.

**Predictions.**
1. At least 2 of the 3 Office generations give `pickup` the edges `at(X,Location)` ->
   reward and -> termination; the prompt requires a state predicate as parent of both.
2. 1b keeps those edges in every run whose start has them, since 1b never removes an edge.
   Those runs reach median success at least 0.9 with the fitted schedule. Runs whose start
   lacks them end like 1g (success 0).
3. 1d removes `at(X,Location)` -> reward in at least half of the runs whose start has it: the
   only evidence for it is mixed conflict sets. Those runs end with success below 0.5.
4. 1g+static keeps `at(X,Location)` in all 10 runs, with at most 2 missing edges per run (the
   `delivered(X)` edges of `deliver`). Median success at least 0.9.

### 3e results, part 2: Office 1b and 1d (20 runs, no failure; `office/summary.md`)

**Generations** (`llm/llama3.3-70b-rewardparent/starts/office`). 3 generations, 19 calls
(one `pickup` answer was a duplicate, asked again), no unreadable answer.
- *`pickup`:* all 9 candidates make `at(X,Location)` a parent of `with(X)`, a needed edge.
  None makes it a parent of the reward or the termination.
- *`deliver`:* one candidate of 9 (generation 0, candidate 1) has `at(X,Location)` -> reward.

**Runs** (per run in `office/summary.md`):

| cond. | runs | `at(X,Location)` -> reward / termination at the end | `at(X,Location)` kept (`pickup`) | missing | wrong | spurious | success, fitted | return (median, last evaluation) | rounds |
|---|---|---|---|---|---|---|---|---|---|
| 1g | 10 | no / no | 0 of 10 | 7 | 0 | 0 | 0.0 | -2,250 | 2 |
| 1b | 10 | no / no | 10 of 10 | 8-9 | 0 | 7-8 | 1.0 | 32 | 2 |
| 1d | 10 | no / no | 10 of 10 | 8 | 0 | 4 | 1.0 | 29 | 2 |

**How the Llama start helps.** `at(X,Location)` enters the abstract state through its edge
to `with(X)`, not through the reward. `with(X)` is a parent of the reward, so
`at(X,Location)` is kept, and the learner can tell `pickup(mail)` from `pickup(coffee)`.
- *The edge needs no data.* It is in the start; the data never show it, since every
  conflict on `at(X,Location)` is a mixed conflict set.
- *Removal (1d) leaves it.* The start's `deliver` edge `at(X,Location)` -> reward is removed
  in round 0 in the 4 runs whose final candidate has it. `deliver` needs no
  `at(X,Location)`: the office is fixed. The `pickup` edge into `with(X)` stays in every 1d
  run; the removal test finds no conflict that would name it.

**The missing counts are not comparable across conditions.** 1b and 1d have more missing
edges than 1g (8-9 against 7) because they keep more predicates. Missing edges are counted
only into compared targets: the reward, the termination, and kept predicates.

**Predictions:**
1. *At least 2 of 3 generations give `pickup` `at(X,Location)` -> reward and -> termination:*
   **failed** (0 of 3). The item predicate comes in through `with(X)` instead.
2. *Runs whose start lacks those edges end like 1g:* **failed**. Every 1b run has success 1.0,
   because `at(X,Location)` is kept through `with(X)`.
3. *1d removes `at(X,Location)` -> reward in at least half of the runs whose start has it:*
   **held** (4 of 4, `deliver`, round 0). *Those runs end with success below 0.5:*
   **failed** (1.0); `deliver` does not need the edge.

### 3e results, part 3: Office 1g+static (10 runs, no failure; `office/summary.md`)

All 10 runs end alike:
- 2 rounds;
- both operators keep `at(X,Location)` and `at(agent,Location)`;
- `at(X,Location)` -> reward and -> termination from the start stay to the end;
- 0 wrong and 0 spurious edges;
- success 1.0 with the fitted schedule, with median return 33 in the last evaluation.

Each run misses 5 edges:
- `at(X,Location)` -> `at(X,Location)` in both operators: the predicate never changes, so no
  pair of rows shows the edge;
- `delivered(X)` -> termination in both operators;
- `delivered(X)` -> reward in `deliver`.

`delivered(X)` is constant within both operators' executions, and nothing in the abstract
state needs it for success.

Why the answer key has `delivered(X)` -> termination in `pickup` at all: the check's
termination target includes "episode over" (the whole task done), not only the operator's
own completion or failure (3n.3).

So the predicates the domain description marks as static stand in for what the LLM supplies
in 1b, here with no spurious edge (1b: 7-8).

**Prediction 4:**
- *`at(X,Location)` kept in all 10 runs:* **held**.
- *At most 2 missing edges per run:* **failed** (5). The self-edge of the static predicate and
  `delivered(X)` -> reward / termination were not foreseen.
- *Median success at least 0.9:* **held** (1.0).

### 3e addendum (2026-12-07, after the predictions; not a prediction)

**Three locks: not built.** An option instead: grade the loop only on the (abstract state,
action) pairs its trajectories visited, not on every legal state.
- *Size.* The Box World diagnostic round (two locks, 100,000 steps) visited:
  - 14,697 distinct ground states (9,156 for `pick_key`, 5,541 for `unlock`), 4% of the
    380,074 legal states;
  - 38,250 distinct (ground state, action) pairs.
- *Three locks.* A 100,000-step round cannot visit more than 100,000 pairs. Ten rounds of
  one run stay under 1M: under a tenth of the 3.0M states x 4 actions = 12M of the full
  check, and on the scale of the two-lock check's 1.5M pairs.
- *What it measures.* Exactness on the visited part of the state space only. An edge whose
  evidence lies only in unvisited states cannot be graded missing: such a check grades the
  loop against what its data could show, not against the domain.

## 3g. Replay of the update on prefixes of the round-0 trajectories (no training, no LLM call)

Taxi with 2 and 3 passengers, 1b, 1d and 1g, seeds 3000 to 3009 (the 100,000-step runs).
The in-scope rows of each run's stored round-0 trajectories with step < N (N = 0, 1k, 2k, 5k, 10k,
25k, 50k, 100k) are fed to the loop's `feed` as the loop feeds whole trajectories: every starting
candidate, decisions repeated until nothing changes, 1d's removal inside those
decisions, the candidates then ranked as in the loop (at N = 0, candidate 0, the one round
0 trains). The best candidate is graded against the simulator check. At N = 100,000 the
replay gives the stored round-0 DBNs and best candidates in all 60 runs (the script
stops otherwise). Script `scripts/dynabs_exp1_replay_prefix.py`; tables
`replay_prefix/summary.md`, `summary.csv`, `runs.csv`; figure `figs/replay_prefix`.

"Needed" counts the 13 needed edges into reward, termination or a predicate the check's DBN
keeps (summed over pickup and drop). The check marks 9 more as needed, into predicates
that are not kept; the loop never compares those targets, so no rule adds them. They are
in the CSV (`needed_all`, `present_all`) and left out of the share, which would otherwise
cap 1g at 0.59 and credit the LLM starts for edges that do not shape the abstraction.

Two "missing" columns, on different edge sets (`runs.csv`, `summary.csv`):

- **missing among the 13** (`missing_among_needed`): the 13 needed edges above that the
  DBN lacks, so share = 1 - missing / 13 (the same set as the share);
- **missing compared** (`missing_compared`): needed edges into reward, termination or a
  predicate the replayed DBN itself keeps, that it lacks. This is the loop's own reading
  (as in `dynabs_exp1_edges.py`); its set grows with the DBN's kept set. The empty DBN at
  N = 0 keeps nothing, so only the 8 needed edges into reward and termination count.

(The table here until 2026-12-07 showed only "missing compared" under the name "missing",
next to the share of the 13; the two did not match, e.g. 8.0 at N = 0 for 1g.)

| setting | N | share of the 13 present: 1b / 1d / 1g | missing among the 13: 1b / 1d / 1g | missing compared: 1b / 1d / 1g |
|---|---|---|---|---|
| Taxi 2 p. | 0 | 0.26 / 0.26 / 0.00 | 9.6 / 9.6 / 13.0 | 8.0 / 8.0 / 8.0 |
| | 10,000 | 0.65 / 0.65 / 0.50 | 4.6 / 4.6 / 6.5 | 3.8 / 3.8 / 3.8 |
| | 100,000 | 1.00 / 1.00 / 1.00 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| Taxi 3 p. | 0 | 0.26 / 0.26 / 0.00 | 9.6 / 9.6 / 13.0 | 8.0 / 8.0 / 8.0 |
| | 10,000 | 0.58 / 0.59 / 0.42 | 5.4 / 5.3 / 7.6 | 4.4 / 4.2 / 4.4 |
| | 100,000 | 0.98 / 0.98 / 0.97 | 0.2 / 0.2 / 0.4 | 0.2 / 0.2 / 0.2 |

Means over 10 seeds; min-max in `summary.md`.

- No wrong edge is added at any N in any run (all 480 replays).
- Missing compared is the same in 1b, 1d and 1g within 0.2 on average at every N: the LLM
  starts hold needed edges, but none into a target the rule compares at that point
  (their kept set is empty, section 3.5), so they do not change what the rule still has
  to find in these trajectories. Among the 13, the LLM starts are ahead by 2 to 3.4 edges up to
  10,000 steps and level by 100,000.
- Spurious edges: the LLM starts bring 7; 1d's removal takes 1b's 6.9 down to 4.6 to 4.8
  at 100,000. Spurious edges that change the kept set at 100,000: 1b 0.3 per run, 1d none.
  They are one edge in 6 of 20 1b runs (Taxi 2 and 3 p., seeds 3002, 3005, 3008 in both),
  `pickup`: in(P,taxi) -> at(P,Location), which adds in(P,taxi) to the kept set. The
  check finds in(P,taxi) constant wherever `pickup`'s precondition holds (false), so it
  never splits a key: the kept set grows, the abstraction does not. Listed per run and N
  in `runs.csv` (`harmful_edges`). Over all 480 replays, 39 hold an edge that enlarges
  the kept set and none an edge that changes the Q-table key, so the figure's solid line
  is labelled "enlarges kept set".
- Final DBNs of the stored runs (not the replay; `replay_prefix/harmful_final.csv`,
  script `scripts/dynabs_exp1_harmful_final.py`): a spurious edge that changes the kept
  set is in 25 of 50 1b runs (Switches 10 of 10, Grabber 6, Taxi 1/2/3 p. 3 each), the
  same 25 in 1c, and in 0 of 50 for 1d and for 1g. They are 3 edges, all from the LLM
  start: Switches `turn_on` on(S) -> termination (adds on(S)); Grabber `put` held(X) ->
  reward and stored(X) -> termination (add held(X), stored(X)); Taxi `pickup` in(P,taxi)
  -> at(P,Location) (adds in(P,taxi)). Each added predicate is constant in the operator's
  scope by the check, so none changes the learner's key in any run (0 of 50). None of the
  added predicates is kept by the check's own DBN. The CSV grades every not-needed edge as
  `never_kept` (adds no predicate to the kept set), `kept_constant_under_precondition` or
  `changes_q_table_key`; over the 50 1b runs: 303 edges, 272 / 31 / 0 (1c the same;
  1d 190 edges, all never kept; 1g none).

This measures how much data the decision rule needs on trajectories collected by one learner;
it is not a smaller budget (that is the sweep, section 3b).

## 3h. Step-based schedule in every round: settings and predictions, written before the runs

Taxi is deterministic. Condition **1g, step rounds** (`followups/step_rounds/`): as 1g with
fitted rounds (section 3d), Taxi with 2 and 3 passengers, seeds 3000 to 3009, 100,000
steps per round, except the schedule of each round's learner: exploration falls linearly
with the round's environment steps from 0.75 to 0.01, reaching 0.01 at 80,000 steps (80%
of the round), then holds (`--round-schedule steps`, `reprel/dynabs/fitted.py`). There is
no counting run. The trainer and executor set one exploration rate per episode, so the
rate is read from the round's step count at each episode's first step and held within
the episode (at most one episode of lag, at most 1,000 steps). The final training is
still run (domain, then fitted) for comparison only; it is not counted in the total.

Reported per run: rounds, the last round's success (its last 20-episode evaluation),
total environment steps (rounds x about 100,000), next to the fitted final training.

Predictions.

1. *Round 0 is the same as with fitted rounds.* In the fitted runs every round-0 episode
   lasts exactly 1,000 steps (100 episodes in 100,000 steps: the empty abstraction never
   finishes a task), so the step schedule gives episode k the rate 0.75 - 0.74 k/80,
   the fitted one's. Round 0 makes the same edge changes as in section 3d in 20 of 20
   runs.
2. *Rounds.* The same number of rounds as with fitted rounds in at least 16 of 20 runs;
   median 3.
3. *Abstraction.* The final DBN is 1g's in 20 of 20 runs (0 missing, 0 wrong edges).
4. *Last round.* Success at least 0.95 in at least 18 of 20 runs, and equal to the fitted
   final training's in at least 16 of 20. In the last round episodes are short (about
   120 to 170 steps), so the step schedule explores over more episodes than the fitted
   one and reaches 0.01 later in steps; 20,000 steps at 0.01 are enough.
5. *Total steps.* Rounds x about 100,000: median 300,000 (fitted rounds with counting
   runs: 600,000; domain-schedule rounds 200,000 plus a 100,000-step final training).

### 3h results (20 runs, no failure; `round_learner/step_rounds.csv`, script `scripts/dynabs_exp1_round_learner.py`)

No code under `reprel/` or `scripts/dynabs_exp1.py` changed between dcc0f41 and the
later commits the runs record. Mean (min-max) over 10 seeds:

| Taxi | rounds (fitted rounds) | last-round success | last-round return | fitted final training success | environment steps of all rounds | fitted rounds, with counting runs |
|---|---|---|---|---|---|---|
| 2 p. | 2.80 (2.00-3.00) (2.80 (2.00-3.00)) | 1.00 (1.00-1.00) | 53.05 (35.79-56.03) | 0.99 (0.95-1.00) | 280,453 (200,011-301,174) | 560,380 (400,010-600,868) |
| 3 p. | 3.10 (3.00-4.00) (3.00 (3.00-3.00)) | 0.99 (0.95-1.00) | 75.20 (39.70-83.95) | 1.00 (1.00-1.00) | 310,280 (300,002-400,024) | 600,409 (600,003-600,964) |

1. *Round 0 the same as with fitted rounds in 20 of 20.* **Failed**: 17 of 20. In Taxi
   2 p. seeds 3000, 3006 and 3007 round 0 ends with a different DBN. The premise was
   wrong: the fitted schedule reaches 0.01 at 80% of the counting run's episodes, and the
   counting run had 100 to 102 episodes, so it ends at episode 80, 81 or 82, not always
   at 80,000 steps. The rates differ slightly from the first episode on in most runs, so
   the trajectories differ (round-0 rows differ in all four runs checked, 3000, 3001,
   3006, 3007), and in three runs the round-0 DBN differs too.
2. *Same number of rounds in at least 16 of 20; median 3.* **Passed**: 19 of 20 (Taxi 3
   p. seed 3008: 4 rounds against 3); median 3.
3. *Final DBN is 1g's in 20 of 20 (0 missing, 0 wrong).* **Passed**: 20 of 20.
4. *Last-round success at least 0.95 in 18 of 20, equal to the fitted final training's in
   16 of 20.* **Passed**: 20 of 20 at or above 0.95 (two at 0.95); equal in 18 of 20.
   Return is lower in two runs with success 1.0 (Taxi 2 p. seed 3000: 35.8; 3 p. seed
   3008: 39.7, against about 55 and 83 elsewhere): the policy succeeds but takes longer.
5. *Total steps median 300,000.* **Passed**: median 300,000 (2 runs at about 200,000, 1
   at 400,000); fitted rounds with counting runs cost twice as much.

## 3i. Missing edges at the end: never seen, or seen and undecided (analysis, no runs)

Written after the analysis (no predictions: it reads stored runs only). Taxi 3
passengers, 10,000 steps per round, patience 3, cap 10 (`followups/patience3`): the 8 runs
of 1b and 1g that end with missing edges (seeds 3000 to 3003 in each). Script
`scripts/dynabs_exp1_unseen_undecided.py`; tables `unseen_undecided/edges.csv` (one row
per missing edge), `conflict_sets.csv` (every stored conflict set that names the edge's
parent on its target), `picks_1c.csv`.

Conflict sets are read from the stored edge reports of every round and candidate (before
and after the round's update). Grades of a missing edge: *target not compared* (its
target is not reward, termination or a predicate the final DBN keeps, so the loop never
checks it), *never seen* (no conflict set on its target names its parent in any round),
*seen, undecided* (a non-singleton or mixed conflict set does).

Per run, mean (min-max) over the 4 runs of each condition:

| cond. | compared set: never seen | compared set: seen, undecided | among the 13: never seen | among the 13: seen, undecided | among the 13: target not compared |
|---|---|---|---|---|---|
| 1b | 0.5 (0-2) | 2.0 (2-2) | 0.5 (0-2) | 1.8 (1-2) | 0.5 (0-2) |
| 1g | 1.5 (0-4) | 1.5 (0-2) | 1.5 (0-4) | 1.5 (0-2) | 2.5 (2-3) |

- **Seen, undecided** (14 of the 22 compared-set missing edges, 7 of 8 runs): always
  `pickup` at(P,Location) -> reward and -> termination, each in a non-singleton conflict
  set of size 2, {at(P,Location), dest(P,Location)}; no mixed conflict set names them.
  Such sets appear in 2 to 12 entries per edge (support 2 to 12), first in round 1 to 6.
  The data never split the pair, so the rule cannot choose: this is where the LLM can help.
- **Never seen** (8 of 22, 3 runs: 1b and 1g seed 3001, 1g seed 3002): `drop`
  dest(P,Location) -> reward and -> termination (seeds 3001, 3002) and, in 1g seed 3002,
  `pickup` at(P,Location) -> reward and -> termination. No conflict set of any kind on
  those targets names the parent: an exploration problem.
- **Target not compared** (12 more among the 13, all in 1g plus 1b seed 3001): edges into
  at(P,Location) for `pickup` and dest(P,Location) for `drop`. The final DBN does not keep
  the target, so the loop never checks it; they follow from the missing edges above.
- **1c at 10,000** (all 5 Taxi 3-passenger runs of `followups/1c/steps_10000` are
  finished and used): 1c stops at the first quiet round (patience 1), not at patience 3, so
  it is compared with 1b under the same rule (`sweep/steps_10000`). In 4 of 5 seeds 1c
  ends with 1b's final DBN and made no LLM call. Seed 3003 met the {at(P,Location),
  dest(P,Location)} conflict set in round 1 and made 6 calls, one per candidate and
  target: 4 of 6 picks right by the check (all 3 reward picks; 1 of 3 termination picks).
  The candidate trained last got at(P,Location) -> reward (right, the edge 1b at the same
  rule misses) and dest(P,Location) -> termination (wrong; at(P,Location) -> termination
  stays missing). So 1c recovered one edge, in one run; the other edges it "has" against
  the patience-3 runs it shares with 1b under the same rule (different trajectories, not
  the LLM).

## 3j. Does success imply the missing edges do not matter? Settings and predictions, written before the evaluation

Runs: every stored Taxi run (474 records: main runs, Llama runs, sweep, follow-ups) that
ends with at least one missing edge (among the 13 or in the compared set) and fitted final
success at least 0.95. There are two: 1b, 3 passengers, 10,000 steps per round, patience 3,
seed 3002 (missing at(P,Location) -> termination and at(P,Location) -> in(P,taxi) for
`pickup`), and 1b, 2 passengers, 10,000 steps, round-0 choice (a), seed 3002. Reference: the
runs of the same folder, setting and condition with 0 missing edges (3 passengers: seed
3004; 2 passengers: seeds 3001 and 3003), and the hand-written D-FOCI abstraction trained
the same way (`reference_fitted`, same seed).

The Q-tables are not stored, so each final training (fitted schedule, 100,000 steps) is
run again with its seeds; it must give the stored evaluation history exactly, or the run
is reported as not reproduced. Then, greedy (evaluation epsilon 0.01, the learner's), no
learning: (a) every start state of the training setting, one episode each (`reset`'s
support: taxi on one of 51 non-depot cells, passengers at distinct depots, destinations at
another depot; 5,508 for 2 passengers, 33,048 for 3), (b) one more passenger, the same
Q-tables and abstraction (3 to 4 passengers: 99,144 start states, a uniform sample of
5,000 with a fixed seed; 2 to 3: all 33,048), (c) success and mean return, next to D-FOCI
under the same evaluation.

Found before the evaluation (structure only): both runs keep, for `pickup`, at(P,Location),
at(taxi,Location), delivered(P) and in(P,taxi); the check keeps at(P,Location) and
at(taxi,Location). The two extra predicates are constant wherever `pickup`'s precondition
holds, and `drop` keeps the check's set. So the Q-table keys split the in-scope states
exactly as the check's DBN does: the missing edges change no key.

Predictions.

1. *Reproduced.* Both final trainings and all D-FOCI references give the stored
   evaluation histories.
2. *(a) All start states.* Success at least 0.95 for the two runs, the references and
   D-FOCI, and the runs within 0.02 of their references in success and within 2 in mean
   return.
3. *(b) One more passenger.* Success at least 0.9 for every policy (the keys are lifted to
   the operator's own passenger, so they transfer), and the runs within 0.03 of their
   references.
4. *Verdict.* The missing edges do not matter for this task family: they change no key,
   so (a) to (c) hold up. If any of 2 or 3 fails for a run but not for its reference, the
   edges were real dependencies the trajectories never exercised.

### 3j results (`eval_missing/policies.csv`, script `scripts/dynabs_exp1_eval_missing.py`)

| policy | role | trained p. | seed | tested p. | start states | success | mean return |
|---|---|---|---|---|---|---|---|
| 1b patience3 | missing edges | 3 | 3002 | 3 | 33048 of 33,048 | 0.9989 | 79.83 |
| 1b patience3 | missing edges | 3 | 3002 | 4 | 5000 of 99,144 | 0.9978 | 107.40 |
| 1b patience3 | reference (0 missing) | 3 | 3004 | 3 | 33048 of 33,048 | 0.9979 | 78.98 |
| 1b patience3 | reference (0 missing) | 3 | 3004 | 4 | 5000 of 99,144 | 0.9980 | 106.78 |
| 1b round0_largest | missing edges | 2 | 3002 | 2 | 5508 of 5,508 | 0.9985 | 52.94 |
| 1b round0_largest | missing edges | 2 | 3002 | 3 | 33048 of 33,048 | 0.9994 | 80.79 |
| 1b round0_largest | reference (0 missing) | 2 | 3001 | 2 | 5508 of 5,508 | 0.9984 | 51.39 |
| 1b round0_largest | reference (0 missing) | 2 | 3001 | 3 | 33048 of 33,048 | 0.9994 | 79.85 |
| 1b round0_largest | reference (0 missing) | 2 | 3003 | 2 | 5508 of 5,508 | 0.9987 | 54.36 |
| 1b round0_largest | reference (0 missing) | 2 | 3003 | 3 | 33048 of 33,048 | 0.9992 | 82.29 |
| D-FOCI (hand-written) | D-FOCI, same seed | 2 | 3001 | 2 | 5508 of 5,508 | 0.9984 | 51.39 |
| D-FOCI (hand-written) | D-FOCI, same seed | 2 | 3001 | 3 | 33048 of 33,048 | 0.9994 | 79.85 |
| D-FOCI (hand-written) | D-FOCI, same seed | 2 | 3002 | 2 | 5508 of 5,508 | 0.9985 | 52.94 |
| D-FOCI (hand-written) | D-FOCI, same seed | 2 | 3002 | 3 | 33048 of 33,048 | 0.9994 | 80.79 |
| D-FOCI (hand-written) | D-FOCI, same seed | 2 | 3003 | 2 | 5508 of 5,508 | 0.9987 | 54.36 |
| D-FOCI (hand-written) | D-FOCI, same seed | 2 | 3003 | 3 | 33048 of 33,048 | 0.9992 | 82.29 |
| D-FOCI (hand-written) | D-FOCI, same seed | 3 | 3002 | 3 | 33048 of 33,048 | 0.9989 | 79.83 |
| D-FOCI (hand-written) | D-FOCI, same seed | 3 | 3002 | 4 | 5000 of 99,144 | 0.9978 | 107.40 |
| D-FOCI (hand-written) | D-FOCI, same seed | 3 | 3004 | 3 | 33048 of 33,048 | 0.9979 | 78.98 |
| D-FOCI (hand-written) | D-FOCI, same seed | 3 | 3004 | 4 | 5000 of 99,144 | 0.9980 | 106.78 |

1. *Reproduced.* **Passed**: all 10 final trainings (5 loop runs, 5 D-FOCI) gave their
   stored evaluation histories exactly.
2. *(a) All start states.* **Passed**: success 0.998 to 0.999 for every policy; the runs
   with missing edges are within 0.002 of their references in success and within 1.6 in
   mean return (3 p.: 0.9989 / 79.83 against 0.9979 / 78.98; 2 p.: 0.9985 / 52.94 against
   0.9984 / 51.39 and 0.9987 / 54.36).
3. *(b) One more passenger.* **Passed**: 0.998 to 0.999 for every policy (4 passengers: a
   uniform sample of 5,000 of 99,144 start states, as set; 3 passengers: all 33,048).
4. *Verdict.* **Held**: the missing edges do not matter for this task family. Each loop
   policy gives exactly the numbers of D-FOCI trained with the same seed, to every printed
   digit: the two abstractions split the states the same way (the extra kept predicates are
   constant in scope), so with the same seeds the learning runs are the same run.

## 3k. Carrying Q-values across rounds: settings and predictions, written before the runs

Taxi 2 and 3 passengers, 1b and 1g, 10,000 and 25,000 steps per round, patience 3, cap 10,
seeds 3000 to 3004, the domain's exploration schedule in every round of every variant
(only the initialization changes); final training as before (fresh learner, 100,000
steps, fitted schedule).

- (A) fresh learner per round: the existing runs of `followups/patience3` (the same
  settings and seeds; the default code path is unchanged, a test checks it).
- (B) `--warm-start projection`: a key of the new abstraction that the learner has not
  seen starts with the old Q-row of its projection (the same ground state under the
  previous round's abstraction). Used when the new kept set contains the old one, per
  operator; otherwise that operator starts from zero, and the fallback is counted.
- (C) `--warm-start offline`: before each round, batch Q-learning over all recorded
  training steps of earlier rounds (D) under the new abstraction: 10 sweeps in recorded
  order, the learner's own update (alpha 0.1, gamma 0.99, subtask reward and terminal), no
  environment step; then online as usual.

Outputs: `followups/warm_start/{projection,offline}/steps_*`, per run: missing edges at
the end, rounds, environment steps (rounds + final training), last-round success and
return, final training success; for 3 passengers at 10,000: new (ground state, action)
pairs per round and conflicts found per round.

Predictions (A's last-round success is 0.0 in all 40 runs).

1. *Last round.* B and C have last-round success at least 0.5 in at least 30 of 40 runs
   each (A: 0 of 40), and at least 0.95 in at least 20 of 40.
2. *Fallbacks.* B falls back to zero in 1g in at most 1 of all round transitions (1g only
   adds edges, so the kept set grows); in 1b in at most 10% of them (when the best
   candidate switches).
3. *Missing edges.* Per run within 1 of A on average in every cell, and not lower in 3
   passengers at 10,000 (warm-started learners explore less, so they meet fewer conflicts).
4. *Exploration.* 3 passengers, 10,000: from round 1 on, B and C record fewer new (ground
   state, action) pairs per round than A (median over runs and rounds lower by at least
   10%), and no more conflicts per round.
5. *Rounds.* Median rounds within 1 of A in every cell.
6. *Final training.* Where the last round reaches 0.95, the separate final training adds
   at most 0.05 success; elsewhere it still adds.

### 3k results (80 new runs, no failure; `followups/warm_start/{runs.csv,per_round.csv}`, script `scripts/dynabs_exp1_warm_summary.py`)

Mean (min-max) over 5 seeds. Environment steps: all rounds + the 100,000-step final
training. In Taxi 2 p. 1b and 1g give the same runs in every variant (the Llama starts
keep nothing, section 3.5).

| steps per round | p. | cond. | variant | missing at end | rounds | environment steps (mean) | last-round success | last-round return | final training success |
|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 2 | 1b | A fresh | 0.0 (0.0-0.0) | 6.4 (5.0-9.0) | 166,321 | 0.00 (0.00-0.00) | -586 (-789--460) | 0.99 (0.95-1.00) |
| 10,000 | 2 | 1b | B projection | 1.2 (0.0-4.0) | 6.0 (5.0-7.0) | 161,358 | 0.00 (0.00-0.00) | -783 (-1043--597) | 0.59 (0.00-1.00) |
| 10,000 | 2 | 1b | C offline | 0.4 (0.0-2.0) | 7.2 (5.0-10.0) | 173,542 | 0.81 (0.05-1.00) | -145 (-948-56) | 0.80 (0.00-1.00) |
| 10,000 | 2 | 1g | A fresh | 0.0 (0.0-0.0) | 6.4 (5.0-9.0) | 166,321 | 0.00 (0.00-0.00) | -586 (-789--460) | 0.99 (0.95-1.00) |
| 10,000 | 2 | 1g | B projection | 1.2 (0.0-4.0) | 6.0 (5.0-7.0) | 161,358 | 0.00 (0.00-0.00) | -783 (-1043--597) | 0.59 (0.00-1.00) |
| 10,000 | 2 | 1g | C offline | 0.4 (0.0-2.0) | 7.2 (5.0-10.0) | 173,542 | 0.81 (0.05-1.00) | -145 (-948-56) | 0.80 (0.00-1.00) |
| 10,000 | 3 | 1b | A fresh | 2.0 (0.0-4.0) | 6.4 (4.0-10.0) | 164,764 | 0.00 (0.00-0.00) | -622 (-778--467) | 0.40 (0.00-1.00) |
| 10,000 | 3 | 1b | B projection | 3.2 (2.0-4.0) | 5.0 (4.0-6.0) | 150,000 | 0.00 (0.00-0.00) | -739 (-1006--214) | 0.20 (0.00-1.00) |
| 10,000 | 3 | 1b | C offline | 2.0 (0.0-4.0) | 6.2 (5.0-8.0) | 162,449 | 0.40 (0.00-1.00) | -299 (-644-84) | 0.40 (0.00-1.00) |
| 10,000 | 3 | 1g | A fresh | 2.4 (0.0-4.0) | 5.8 (4.0-10.0) | 158,588 | 0.00 (0.00-0.00) | -625 (-778--467) | 0.20 (0.00-1.00) |
| 10,000 | 3 | 1g | B projection | 3.6 (2.0-4.0) | 4.6 (4.0-5.0) | 146,000 | 0.00 (0.00-0.00) | -802 (-1010--214) | 0.00 (0.00-0.00) |
| 10,000 | 3 | 1g | C offline | 2.4 (0.0-4.0) | 6.2 (5.0-8.0) | 162,486 | 0.20 (0.00-1.00) | -496 (-901-84) | 0.20 (0.00-1.00) |
| 25,000 | 2 | 1b | A fresh | 0.0 (0.0-0.0) | 5.0 (4.0-6.0) | 227,144 | 0.00 (0.00-0.00) | -667 (-734--478) | 0.99 (0.95-1.00) |
| 25,000 | 2 | 1b | B projection | 0.0 (0.0-0.0) | 4.6 (4.0-5.0) | 216,609 | 0.02 (0.00-0.10) | -653 (-877--381) | 0.99 (0.95-1.00) |
| 25,000 | 2 | 1b | C offline | 0.0 (0.0-0.0) | 4.6 (4.0-5.0) | 215,908 | 1.00 (1.00-1.00) | 56 (55-56) | 0.99 (0.95-1.00) |
| 25,000 | 2 | 1g | A fresh | 0.0 (0.0-0.0) | 5.0 (4.0-6.0) | 227,144 | 0.00 (0.00-0.00) | -667 (-734--478) | 0.99 (0.95-1.00) |
| 25,000 | 2 | 1g | B projection | 0.0 (0.0-0.0) | 4.6 (4.0-5.0) | 216,609 | 0.02 (0.00-0.10) | -653 (-877--381) | 0.99 (0.95-1.00) |
| 25,000 | 2 | 1g | C offline | 0.0 (0.0-0.0) | 4.6 (4.0-5.0) | 215,908 | 1.00 (1.00-1.00) | 56 (55-56) | 0.99 (0.95-1.00) |
| 25,000 | 3 | 1b | A fresh | 0.4 (0.0-2.0) | 5.8 (4.0-8.0) | 246,590 | 0.00 (0.00-0.00) | -738 (-917--635) | 0.80 (0.00-1.00) |
| 25,000 | 3 | 1b | B projection | 0.0 (0.0-0.0) | 6.4 (4.0-8.0) | 260,855 | 0.00 (0.00-0.00) | -743 (-960--562) | 1.00 (1.00-1.00) |
| 25,000 | 3 | 1b | C offline | 0.0 (0.0-0.0) | 6.2 (4.0-8.0) | 256,290 | 1.00 (1.00-1.00) | 84 (83-84) | 1.00 (1.00-1.00) |
| 25,000 | 3 | 1g | A fresh | 0.4 (0.0-2.0) | 5.8 (4.0-8.0) | 246,590 | 0.00 (0.00-0.00) | -738 (-917--635) | 0.80 (0.00-1.00) |
| 25,000 | 3 | 1g | B projection | 0.0 (0.0-0.0) | 6.4 (4.0-8.0) | 260,855 | 0.00 (0.00-0.00) | -743 (-960--562) | 1.00 (1.00-1.00) |
| 25,000 | 3 | 1g | C offline | 0.0 (0.0-0.0) | 6.2 (4.0-8.0) | 256,290 | 1.00 (1.00-1.00) | 84 (83-84) | 1.00 (1.00-1.00) |

Taxi 3 passengers, 10,000 steps per round, 1b and 1g pooled (round 0 is the same in all
variants: median 2,909 new pairs, 9 conflicts):

| variant | rounds from round 1 on (10 runs) | new (ground state, action) pairs per round: median / mean | conflicts found per round: median / mean |
|---|---|---|---|
| A fresh | 51 | 3,865 / 3,724 | 41 / 36.6 |
| B projection | 38 | 2,202 / 2,319 | 34 / 36.9 |
| C offline | 52 | 2,656 / 3,360 | 31 / 42.8 |

1. *Last round at least 0.5 in 30 of 40, at least 0.95 in 20 of 40, for B and C.*
   **Failed for B, passed for C**: B 0 of 40 at 0.5 or more; C 31 of 40 at 0.95 or more
   (all 20 runs at 25,000 steps, 11 of 20 at 10,000).
2. *Fallbacks.* **Passed**: B never fell back to zero (0 of 178 round transitions); the
   kept set never shrank.
3. *Missing edges within 1 of A, not lower at 3 p., 10,000.* **Failed for B, passed for
   C.** B ends with more missing edges at 10,000 steps (2 p.: 1.2 against 0; 3 p. 1g: 3.6
   against 2.4) and stops earlier at 3 p., 10,000 (median 5 rounds against 6). C is within
   0.4 of A everywhere. At 25,000 steps, 3 p., both B and C end with 0 against A's 0.4.
4. *Fewer new pairs from round 1 on (median at least 10% lower), no more conflicts.*
   **Passed on medians**: new pairs -43% (B) and -31% (C); conflicts per round, median 34
   (B) and 31 (C) against 41. C's mean is higher (42.8 against 36.6): a few rounds find
   many conflicts.
5. *Median rounds within 1 of A.* **Passed** in all 8 cells.
6. *Final training.* **Passed**: in the 31 C runs whose last round reaches 0.95 the final
   training adds nothing (final minus last: -0.05 to 0); where the last round is lower it
   still adds.

Why B does not learn (diagnostic, scratch only, not a stored result): round 0 keeps no
predicate in 1g and in 1b (empty kept set), so its Q-table has one row; projection gives
every key of round 1 that row, a uniform prior learned by a policy that never succeeded.
It removes the optimism of zero initialization (an untried action no longer looks better),
and training episodes stay at about 1,000 steps. Replaying Taxi 2 p. 1g seed 3001 at
25,000 steps (the stored per-round models; "as run" reproduces the stored evaluations
exactly) without the carry out of round 0: 83 training episodes in round 3 against 29, and
success 0.2 against 0.0. Each round also restarts exploration at 0.75, so carried values
improve slowly either way; C instead replays all of D 10 times under the new abstraction.

## 3l. Exact minimum DBN: settings and predictions, written before the computation

For every finished run of 1b, 1c, 1d and 1g in the five settings (100,000 steps per
round), per operator and target: the smallest set S of predicates such that, in all
recorded trajectories of the run, any two rows with the same action, the same values on S
and the same out-of-scope part (so their conflict set is singleton or non-singleton)
have the same target value; a minimum hitting set of the run's conflict sets. Candidate
predicates per operator are at most 5, so every subset is checked (exact, no solver
heuristics); the time is reported. Compared with the loop's final DBN: edges beyond the
minimum, and whether the minimum is unique.

Predictions.

1. *1g's final DBN is a minimum* in every run with 0 missing edges: no edge beyond the
   minimum and, where the minimum is unique, the same set.
2. *1b and 1c carry edges beyond the minimum* in every run that has a spurious edge in its
   final DBN (all of them, section 3g), 1d in fewer (removal).
3. *Unique minimum* for every target with a singleton conflict set for each of its
   parents; not unique where a non-singleton conflict set was never split (Taxi
   at(P,Location) / dest(P,Location)).
4. *Time* under 60 s per run.

### 3l results (200 runs, 2,440 targets; `min_dbn/targets.csv`, script `scripts/dynabs_exp1_min_dbn.py`)

Compared targets only (reward, termination, predicates the final DBN keeps), mean
(min-max) per run:

| cond. | setting | runs | edges beyond the minimum per run | runs with any | runs whose final DBN contains a minimum on every compared target | seconds per run |
|---|---|---|---|---|---|---|
| 1b | switches | 10 | 2.0 (2.0-2.0) | 10 | 10 | 0.1 (0.1-0.1) |
| 1b | grabber | 10 | 2.4 (0.0-4.0) | 6 | 10 | 0.2 (0.2-0.2) |
| 1b | taxi_p1 | 10 | 0.6 (0.0-2.0) | 3 | 10 | 2.3 (2.1-2.6) |
| 1b | taxi_p2 | 10 | 0.6 (0.0-2.0) | 3 | 10 | 2.5 (2.3-2.8) |
| 1b | taxi_p3 | 10 | 0.6 (0.0-2.0) | 3 | 10 | 2.9 (2.4-4.4) |
| 1c | switches | 10 | 2.0 (2.0-2.0) | 10 | 10 | 0.1 (0.1-0.1) |
| 1c | grabber | 10 | 2.4 (0.0-4.0) | 6 | 10 | 0.2 (0.2-0.2) |
| 1c | taxi_p1 | 10 | 0.6 (0.0-2.0) | 3 | 10 | 2.4 (2.2-2.9) |
| 1c | taxi_p2 | 10 | 0.6 (0.0-2.0) | 3 | 10 | 2.5 (2.3-2.8) |
| 1c | taxi_p3 | 10 | 0.6 (0.0-2.0) | 3 | 10 | 2.9 (2.5-4.5) |
| 1d | switches | 10 | 0.0 (0.0-0.0) | 0 | 10 | 0.1 (0.1-0.1) |
| 1d | grabber | 10 | 0.0 (0.0-0.0) | 0 | 10 | 0.2 (0.2-0.2) |
| 1d | taxi_p1 | 10 | 0.0 (0.0-0.0) | 0 | 10 | 2.3 (2.1-2.6) |
| 1d | taxi_p2 | 10 | 0.0 (0.0-0.0) | 0 | 10 | 2.6 (2.3-3.0) |
| 1d | taxi_p3 | 10 | 0.0 (0.0-0.0) | 0 | 10 | 3.1 (2.6-4.5) |
| 1g | switches | 10 | 0.0 (0.0-0.0) | 0 | 10 | 0.1 (0.1-0.1) |
| 1g | grabber | 10 | 0.0 (0.0-0.0) | 0 | 10 | 0.2 (0.2-0.2) |
| 1g | taxi_p1 | 10 | 0.0 (0.0-0.0) | 0 | 10 | 2.4 (2.2-2.8) |
| 1g | taxi_p2 | 10 | 0.0 (0.0-0.0) | 0 | 10 | 2.5 (2.3-2.8) |
| 1g | taxi_p3 | 10 | 0.0 (0.0-0.0) | 0 | 10 | 3.0 (2.5-4.4) |

1. *1g's final DBN is a minimum.* **Passed**: no edge beyond the minimum in any 1g run.
2. *1b and 1c carry edges beyond the minimum, 1d fewer.* **Passed**: 1b and 1c in 25 of
   50 runs each (the same runs, the edges that enlarge the kept set, section 3g), 1d in
   none.
3. *Unique minimum where every parent has a singleton conflict set; not unique where a
   non-singleton conflict set was never split.* **Passed, the second half vacuous**: the
   minimum is unique for every compared target of every run; at 100,000 steps no
   non-singleton conflict set stays unsplit. No final DBN misses an edge of its minimum.
4. *Under 60 s per run.* **Passed**: 0.1 to 4.5 s per run, 201 s for all 200 (2 workers,
   exhaustive search over at most 5 predicates).

## 3m. Follow-ups to 3i-3l (analysis of stored runs, no new run; no predictions)

Scripts: `scripts/dynabs_exp1_tie_trigger.py` (items 1-2, `tie_trigger/`),
`scripts/dynabs_exp1_offline_vs_dfoci.py` (item 3,
`followups/warm_start/offline_vs_dfoci.csv`), `scripts/dynabs_exp1_partition.py` (item 4,
`partition/`). Office 1b and 1d (item 5) are in section 3e, part 2.

### 3m.1 Why 1c at 10,000 steps did not ask the LLM in 4 of 5 seeds

The LLM is asked only in the model test (`reprel/dynabs/update.py`, `decide`, the block
after `if ledger.unresolved(minimum)`): for a non-singleton conflict set (`JOINT` evidence)
with support at least `min_support` (1 here), on a target with no singleton conflict set in
sight (`item.target not in pending`), when the DBN has no edge yet from any of its
predicates to the target. Non-singleton conflict sets that only the edge check finds are
never sent to the LLM; that path adds edges from singleton conflict sets only.

| seed | rounds 1c ran | LLM calls | {at(P,Location), dest(P,Location)} when 1c decided | first round in 1b, patience 3 | 1c final DBN = 1b's (first quiet round) |
|---|---|---|---|---|---|
| 3000 | 0-1 | 0 | never | 3 | yes |
| 3001 | 0-1 | 0 | never | 2 | yes |
| 3002 | 0-1 | 0 | never | 6 | yes |
| 3003 | 0-2 | 6 | round 1 (model test and edge check) | 1 | no |
| 3004 | 0-2 | 0 | never | never | yes |

1c stops at the first quiet round (patience 1); in the four seeds without a call it
stopped before the conflict set appeared, and its run is 1b's under the same rule.

### 3m.2 The tie: operator, target, true parents

Operator `pickup`, targets reward and termination (once also the next value of
`in(P,taxi)`). Only `at(P,Location)` is a true parent (answer key `keys/taxi_p3.json`);
`dest(P,Location)` is not. In none of the 21 (run, target) cases with this conflict set
(1b and 1g, patience 3 and first quiet round; 1c) does a singleton conflict set on that
target naming either predicate appear in the same or a later round
(`tie_trigger/after_tie.csv`). 1c seed 3003 picked `at(P,Location)` for the reward in 3 of
3 candidates (right) and `dest(P,Location)` for the termination in 2 of 3 (wrong, the
trained candidate among them); the wrong picks stay unconfirmed: nothing replaces them.

### 3m.3 Warm start (C) against D-FOCI's 100,000 steps

Environment steps of the rounds only (no final training), last round's last evaluation;
mean (min-max) over 5 seeds. D-FOCI: `reference_fitted`, same seeds.

| setting | C round steps | C last-round success | C last-round return | D-FOCI success (100k) | D-FOCI return |
|---|---|---|---|---|---|
| 10k, 2 p. (1b = 1g) | 73,542 (50,888-102,203) | 0.81 (0.05-1) | -145 (-948 to 55.9) | 1.00 (1-1) | 48.0 (17.1-55.9) |
| 10k, 3 p., 1b | 62,449 (50,000-80,879) | 0.40 (0-1) | -299 (-644 to 83.9) | 0.98 (0.95-1) | 79.9 (74.0-83.7) |
| 10k, 3 p., 1g | 62,486 (50,000-80,879) | 0.20 (0-1) | -496 (-902 to 83.8) | 0.98 (0.95-1) | 79.9 (74.0-83.7) |
| 25k, 2 p. (1b = 1g) | 115,908 (100,608-126,180) | 1.00 (1-1) | 55.7 (55.4-55.9) | 1.00 (1-1) | 48.0 (17.1-55.9) |
| 25k, 3 p. (1b = 1g) | 156,290 (100,548-201,418) | 1.00 (1-1) | 83.7 (83.4-84.0) | 0.98 (0.95-1) | 79.9 (74.0-83.7) |

D-FOCI first reaches success 0.9 at 80,000-100,000 steps; that is where its fitted
exploration schedule reaches its end value, so step counts are not a clean comparison of
learning speed.

### 3m.4 Same partition as D-FOCI? (`partition/runs.csv`, `partition_stdout_2.txt`)

Per Taxi run, the final abstraction against the hand-written D-FOCI abstraction: do they
put the same ground states in the same abstract state, per (operator, action)?
*Start states*: every start state with every pickup instance. *Visited states*: the
states of 300 random-action episodes, without states where the operator's termination
already holds (the executor keys them, but a terminal update never reads them; counting
them made D-FOCI look finer in almost every run, `partition/superseded_with_terminal_states_*.csv`).

| folder | runs | 0 missing edges | same on start states | same on visited | D-FOCI finer (visited) | loop finer (visited) |
|---|---|---|---|---|---|---|
| main runs (`runs/`) | 165 | 165 | 165 | 165 | 0 | 0 |
| followups/1c/steps_10000 | 10 | 2 | 3 | 2 | 4 | 4 |
| followups/1c/steps_25000 | 10 | 10 | 10 | 10 | 0 | 0 |
| followups/fitted_rounds | 20 | 20 | 20 | 20 | 0 | 0 |
| followups/patience3/steps_10000 | 20 | 12 | 13 | 13 | 7 | 0 |
| followups/patience3/steps_25000 | 20 | 18 | 18 | 18 | 2 | 0 |
| followups/round0_largest/steps_10000 | 10 | 2 | 4 | 3 | 7 | 0 |
| followups/round0_largest/steps_25000 | 10 | 7 | 7 | 7 | 3 | 0 |
| followups/step_rounds | 20 | 20 | 20 | 20 | 0 | 0 |
| followups/warm_start/offline/steps_10000 | 20 | 11 | 11 | 11 | 9 | 0 |
| followups/warm_start/offline/steps_25000 | 20 | 20 | 20 | 20 | 0 | 0 |
| followups/warm_start/projection/steps_10000 | 20 | 6 | 9 | 7 | 13 | 0 |
| followups/warm_start/projection/steps_25000 | 20 | 20 | 20 | 20 | 0 | 0 |
| llm/llama3.3-70b | 90 | 90 | 90 | 90 | 0 | 0 |
| sweep/steps_10000 | 20 | 6 | 7 | 6 | 14 | 0 |
| sweep/steps_100000 | 20 | 20 | 20 | 20 | 0 | 0 |
| sweep/steps_2000 | 20 | 0 | 2 | 0 | 20 | 0 |
| sweep/steps_25000 | 20 | 14 | 14 | 14 | 6 | 0 |
| sweep/steps_5000 | 20 | 1 | 2 | 1 | 19 | 0 |

- All 444 runs with no missing edge (answer key, README 3g) partition visited states as
  D-FOCI does. So do 3 of the 111 runs with a missing edge (1b p3 seed 3002 in patience 3
  and in warm start projection; round0_largest 1b p2 seed 3002): their missing edge never
  splits a visited state.
- The other 108 runs with a missing edge: D-FOCI finer in 104, loop finer in 4 (1c at
  10,000 steps: p2 seeds 3000, 3003, 3004; p3 seed 3003).
- Start states alone miss 8 differences (same on start states, D-FOCI finer on visited).
- "0 missing edges" and "same partition on visited states" agree in 552 of 555 runs.

## 3n. Audit of the simulator check in Office, and two restricted versions (analysis, no training)

Report only: the answer key (`keys/*.json`) stays as it is. New code:
`reprel/data_driven/restricted.py` (lifter wrappers, tests in
`tests/test_data_driven_restricted.py`), `scripts/dynabs_exp1_key_audit.py` (one variant
per call, flags `--region`, `--reachable`, `--same-context`),
`scripts/dynabs_exp1_key_audit_summary.py`. Outputs in `key_audit/`. The recomputed
default check equals the stored key for every operator of Office, Taxi 2 and Taxi 3
passengers (`key_audit/current_vs_stored.csv`).

### 3n.1 How the check builds the pairs it compares

- **From enumeration**, not from trajectories or samples: `all_states` lists every legal
  state through the domain adapter (`scripts/dynabs_exp1_key.py:59-69`; Office:
  `reprel/domains/office_adapter.py:118-132`), and `derive_truth` is called on them with
  `in_scope=True` (`scripts/dynabs_exp1_key.py:144`).
- For each state, every instance whose **precondition** holds
  (`reprel/data_driven/rows.py:137-144`), every action, one simulator step
  (`reprel/data_driven/truth.py:84-96`). A *situation* is (values of the predicates, lifted
  action); its outcome is the **set** of outcomes over all ground states with those values.
- A predicate is a parent of a target when two situations that agree on every other
  predicate and the action, and differ in it, have different outcome sets
  (`truth.py:100-110`).
- **No explicit masking.** A predicate gets no edge only when it never varies among the
  enumerated in-scope situations (`constant`, `truth.py:115-117`). The precondition is
  the only filter. The failure condition is not used to restrict states; under the
  learner's semantics failure is "precondition broken after the step", which only shows up
  as an outcome (`rows.py:215-228`).

### 3n.2 Preconditions (`reprel/domains/office_planning.py:25-41`, `reprel/domains/taxi_planning.py:24-40`)

| domain | operator | precondition | termination |
|---|---|---|---|
| Office | pickup(X) | at(agent,L0), at(X,L), not with(X) | with(X) |
| Office | deliver(X) | at(agent,L0), with(X), office(L) | delivered(X) |
| Taxi | pickup(P) | at(taxi,L0), at(P,L), not in(Q,taxi), not delivered(P) | in(P,taxi) |
| Taxi | drop(P) | at(taxi,L0), in(P,taxi), dest(P,L) | delivered(P) |

Office leaves out `not delivered(X)` in both operators; Taxi's pickup has it (so in Taxi
`delivered(P)` and `in(P,taxi)` are constant in pickup's scope and get no edge).

### 3n.3 Termination

- **Subtask:** goal only, `with(X)` / `delivered(X)` (table above). The failure
  condition is the precondition broken after a step without completing
  (`reprel/execution/subtask.py:30`); it is on for Office and Taxi (`failing=True`,
  `reprel/dynabs/taxi.py:49`, used by `reprel/dynabs/office.py:59-60`). In Office it
  hardly applies: `at(agent,L0)` and `at(X,L)` always hold, `not with(X)` / `with(X)`
  change only by completion (or, for deliver(a..d, office), never).
- **The check's termination target mixes both:** completes / fails / *episode over* /
  continues (`rows.py:225-230`). "Episode over" is the environment's success
  (`reprel/domains/office.py:142`), the task `deliver_both` (`reprel/dynabs/office.py:46`,
  `reprel/domains/office.py:29`).

### 3n.4 The pairs that make the edges needed (default check; `key_audit/office/current.json`, `pairs`)

The check does not depend on the seed (it enumerates); the pairs below hold for every run.

- **pickup: delivered(X) -> termination.** Instance pickup(mail), action right, agent at
  (3,4), mail at (7,4), with(mail) false.
  A: delivered(mail) false (other atoms: none) -> *continues*.
  B: delivered(mail) true, with(coffee), with(office) -> *episode over*: the step enters
  the office, coffee is delivered and `deliver_both` holds.
  With delivered(mail) false the episode can never end in this step (mail would need to be
  held), so the outcome sets differ: the edge stands for "the other item finishes the
  task". The enumerator includes such states because it excludes only goal states
  (`office_adapter.py:94`); after mail is delivered the agent is still acting.
- **deliver: at(X,Location) -> reward.** Agent at (3,4), action right (into the office).
  A: deliver(a), with(a) -> reward -0.1 (a is never delivered; deliver(a) never ends).
  B: deliver(coffee), with(coffee) -> reward 10.9 (completes).
  **The premise "the agent carries X, so at(X,Location) equals at(agent,Location)" does not
  hold here:** items never move (`reprel/domains/office.py:4`, "items are static"), so
  at(X,Location) is the item's fixed cell and tells which item X is. The edge is needed
  because `with(X)` also holds for the visited markers a, b, c, d and office, so
  deliver(a) etc. are in scope, and they never complete.
- **deliver: delivered(X) -> termination.** deliver(coffee), agent at (0,0), action up.
  A: delivered(coffee) false -> *continues*. B: with(coffee) and delivered(coffee) both
  true -> *completes* (the termination already holds in the next state). Both can be true:
  after delivering, the agent can walk back over the coffee cell.

### 3n.5 Options

- **A (region):** keep an instance only where its termination does not hold yet, and add
  `not delivered(X)` to Office's pickup and deliver (only in what the check uses). The
  negated failure condition is the precondition, already required.
- **B (reachable):** keep only (ground state, instance) pairs among the in-scope rows of
  the run's trajectories (all rounds); one key per run. All recorded pairs matched an
  enumerated state.
- **B' (reachable, same context; added):** as B, but two situations are compared only when
  they also agree on the out-of-scope part (the other objects). Reason: under B a
  situation's outcome set covers only the contexts the run visited, so two situations
  can differ by which contexts happened to be visited. In Taxi pickup this makes
  dest(P,Location) a "parent" of reward and termination (a failure happens when the taxi
  picks up another passenger standing on the same depot); B' removes it.

### 3n.6 Missing edges per operator

Office seed 3000 (1b and 1d have the same trajectories: both trained the same round-0
candidate). Missing edges as in README 3g (needed edges into reward, termination or a
predicate the variant's key keeps, not in the final DBN):

| cond. | operator | current | A | B | A+B | B' | A+B' | missing under current |
|---|---|---|---|---|---|---|---|---|
| 1b | pickup | 5 | 3 | 3 | 3 | 3 | 3 | at(X,Location) -> at(X,Location); at(X,Location) -> reward; at(X,Location) -> terminated; delivered(X) -> delivered(X); delivered(X) -> terminated |
| 1b | deliver | 4 | 2 | 0 | 0 | 0 | 0 | at(X,Location) -> delivered(X); at(X,Location) -> reward; at(X,Location) -> terminated; delivered(X) -> reward |
| 1d | pickup | 5 | 3 | 3 | 3 | 3 | 3 | at(X,Location) -> at(X,Location); at(X,Location) -> reward; at(X,Location) -> terminated; delivered(X) -> delivered(X); delivered(X) -> terminated |
| 1d | deliver | 5 | 2 | 0 | 0 | 0 | 0 | at(X,Location) -> delivered(X); at(X,Location) -> reward; at(X,Location) -> terminated; delivered(X) -> reward; delivered(X) -> terminated |

Taxi, 10,000 steps per round, mean (min-max) over 5 seeds (1b and 1g: patience 3; 1c:
patience 1):

| p. | cond. | operator | current | A | B | A+B | B' | A+B' |
|---|---|---|---|---|---|---|---|---|
| 2 | 1b | pickup | 0.0 (0-0) | 0.0 (0-0) | 2.8 (2-3) | 2.8 (2-3) | 0.0 (0-0) | 0.0 (0-0) |
| 2 | 1b | drop | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) |
| 2 | 1g | pickup | 0.0 (0-0) | 0.0 (0-0) | 3.0 (3-3) | 3.0 (3-3) | 0.0 (0-0) | 0.0 (0-0) |
| 2 | 1g | drop | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) |
| 2 | 1c | pickup | 0.6 (0-1) | 0.6 (0-1) | 2.2 (2-3) | 2.2 (2-3) | 0.6 (0-1) | 0.6 (0-1) |
| 2 | 1c | drop | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) |
| 3 | 1b | pickup | 1.6 (0-3) | 1.6 (0-3) | 4.4 (3-6) | 4.4 (3-6) | 1.6 (0-3) | 1.6 (0-3) |
| 3 | 1b | drop | 0.6 (0-3) | 0.6 (0-3) | 0.6 (0-3) | 0.6 (0-3) | 0.6 (0-3) | 0.6 (0-3) |
| 3 | 1g | pickup | 3.2 (0-4) | 3.2 (0-4) | 6.2 (3-7) | 6.2 (3-7) | 3.2 (0-4) | 3.2 (0-4) |
| 3 | 1g | drop | 1.2 (0-3) | 1.2 (0-3) | 1.2 (0-3) | 1.2 (0-3) | 1.2 (0-3) | 1.2 (0-3) |
| 3 | 1c | pickup | 1.8 (0-3) | 1.8 (0-3) | 4.2 (2-6) | 4.2 (2-6) | 0.6 (0-3) | 0.6 (0-3) |
| 3 | 1c | drop | 2.4 (0-3) | 2.4 (0-3) | 2.4 (0-3) | 2.4 (0-3) | 2.4 (0-3) | 2.4 (0-3) |

**Edges that move from missing to not needed** (`key_audit/moved.csv`):

- Office, A: pickup delivered(X) -> delivered(X), delivered(X) -> termination; deliver
  delivered(X) -> reward, delivered(X) -> termination, at(X,Location) -> delivered(X).
- Office, B (and A+B, B', A+B'): the above, plus deliver at(X,Location) -> reward and
  -> termination. In pickup at(X,Location) -> at(X,Location), -> reward, -> termination
  stay needed under every option (they tell which item is picked up).
- Taxi, A: none (Taxi's preconditions already fix delivered(P) and in(P,taxi)).
- Taxi, B': only in 1c, 3 passengers (patience 1, 2-3 rounds): at(P,Location) -> reward
  (seeds 3000, 3004), -> termination (3000, 3003, 3004), at(taxi,Location) ->
  at(P,Location) (3004). Those runs' trajectories never show them: the "never seen"
  edges of 3i. Under B Taxi pickup instead gains 2-3 edges (dest(P,Location) -> reward,
  -> termination, -> dest(P,Location); once at(P,Location) -> termination): spurious, see
  B'.

**Expectation** ("delivered(X) edges go away under A, at(X,Location) edges in deliver only
under B"): **holds**, with two qualifications. B alone also removes the delivered(X)
edges (delivered(X) is false in every recorded in-scope row). And the at(X,Location)
edges in deliver are not about the agent carrying X: they separate the deliverable items
from the visit markers, which never occur as deliver instances in the trajectories.

**Empty-start seeds in Office:** 10 (1g, seeds 3000-3009; their round-0 DBN has no edge).
The 10 1g+static runs start with edges.

## 4. Predictions

1. *1 passenger: no pair needs an other-object predicate and none is undecided.* **Passed**
   (10 of 10 runs).
2. *2 and 3 passengers: the pairs where another passenger matters need an other-object
   predicate, they equal the violating pairs, and no edge is added for them.* "No edge
   added": **passed** (0 edges in 20 runs). "Equal": **failed for 2 passengers** (equal in
   1 of 10 runs; in the others a subset, 0 to 3 violating pairs not detected, none wrong),
   **passed for 3 passengers** (10 of 10 runs, full simulator check).
3. *1c fixes pairs with a non-singleton conflict set in fewer rounds than 1b.* **Failed** (Llama 3.3 70B;
   section 4b, prediction 5).
4. *1d: no harmful removal.* **Passed** (Llama 3.3 70B, 0 in 50 runs; section 4b,
   prediction 6).
5. *1e: a singleton conflict set restores the edge in every run, and no other edge is
   added.* "No other edge": **passed** (105 of 105). "In every run": **failed** (75 of
   105). The 30 misses are the six edges whose target is not compared; they cannot be
   restored by design.

## 4b. Predictions of section 2b, Llama 3.3 70B

Only `llama3.3:70b` was run through the loop; one LLM was asked for. `qwen3:30b` made no
generation; `gpt-oss:120b` made its generations and 2 early 1b runs (Taxi, 1 passenger,
seeds 3000 and 3001; its folder), used nowhere here. So each verdict below is for Llama,
and prediction 7 was not tested.

1. *Format.* **Passed** for Llama: 57 of 57 calls readable on the first try, no retry, no
   failed call. Not tested for the other two.
2. *Starts miss a needed edge and have a spurious one.* **Passed**: all 44 distinct starts
   miss at least one needed edge and have at least one spurious edge (`starts.md`).
3. *1b: 0 wrong edges, needed edges present where exposed, spurious edges of the start
   stay.* **Passed**: 0 wrong edges in 50 runs; 0 needed edges missing at the end (between
   DBN predicates, section 7); every spurious edge of the start is still there at the end
   (Grabber 76, Switches 20, Taxi 69 per setting; spurious at the end = spurious left from
   the start).
4. *Pairs that need an other-object predicate equal the violating pairs wherever reach is
   1.* **Failed in one run of 11**: with 3 passengers reach is 1 in 10 of 10 runs and the
   two are equal in all 10; with 2 passengers reach is 1 in one run (seed 3008), where 11
   of the 12 violating groups need an other-object predicate and 1 has mixed conflict sets only. The same
   in 1b, 1c and 1d (and 1g).
5. *1c settles ties in fewer rounds than 1b, with no more wrong edges.* **Failed**. One
   tie in 50 runs. Rounds: 3 in 1c and 3 in 1b. Wrong edges: 1c added one (Llama's pick
   `dest(P,Location) -> terminated`), which the data replaced in the next round; 1b added
   none. One tie is too few to say more about LLM tie-breaking.
6. *1d: no harmful removal, and at least one spurious edge removed.* **Passed**: 0 needed
   edges removed in 121 removals; spurious edges removed in every setting (Grabber 33,
   Switches 20, Taxi 28 / 20 / 20).
7. *Across models.* Not tested (one model).

## 5. Proven vs measured

Proven (follows from the rule, deterministic domains): a detected pair is a violating
pair; a singleton conflict set names a predicate the result depends on; a missing-predicate
conflict cannot be fixed by any Skolem-constant predicate.

Measured (these runs only): reach, visited, how many violating pairs 100,000 steps of trajectories
detects, that every detected pair got the right status, the restoration counts of 1e, and
all success and return numbers.

Not verified: one printed pair of full ground states for a singleton conflict set. (The
reason for Switches' zero success was found: the learner's actions, section 1.0.)

## 6. Changes from the plan, and provenance

- The prompts of 1b to 1d differ from those of earlier experiments: `Generate/prompts/exp1/`
  holds copies in which only the `Rewards:` line of each rules file is rewritten to the
  intrinsic subtask reward (step cost; each operator adds its own bonus or penalty). The
  earlier files are untouched.
- 1b to 1d use three independent generations of starting DBNs per domain; seed s uses
  generation s mod 3. The LLM pick within a non-singleton conflict set (1c) uses temperature 0.0.
- Code of the runs: the 105 runs of 1e and 21 of the 50 runs of 1a used the runner of
  commit 5874bea; the other 29 runs of 1a used the runner of cb093f0. All records name
  cb093f0, the commit checked out at the time. Two 1a runs written by the later runner were
  rerun from cb093f0 and gave the same content (the later records carry two extra empty
  fields). `code_at_1e/` holds the patch and the hashes of the sources during 1e (the code that
  produced the 1e records).
- The machine slept for 5 h 16 min during 1e (lid closed); no run failed. Later batches run
  with sleep blocked.
- The ranking of candidates was replaced before the local-model 1b to 1d runs (section
  1.1). Runs recorded under the earlier ranking are kept and marked "old scoring".

## 6b. DBN GIFs

One GIF per run of 1b, 1c, 1d and 1g shows how the run's final DBN was built, replayed
from the stored rows (no new run, no LLM call): per operator and round, one frame per
change with the DBN before and after it and an example pair from the trajectories, then the
end-of-round scores and the final DBN against the simulator check. Only two samples are
committed, `figs/dbn_gifs/1b_taxi_p2_3000.gif` and `figs/dbn_gifs/1c_taxi_p3_3000.gif`
(with their frames); the folder is otherwise in `.gitignore` (643 MB for all 200).
Regenerate all of them, from the repository root, into `figs/dbn_gifs/`:

    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_dbn_gif.py \
        --out results/dynabs/exp1/llm/llama3.3-70b --conditions 1b 1c 1d
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_dbn_gif.py \
        --out results/dynabs/exp1 --conditions 1g

One run: `--runs <run>` instead of `--conditions`. About 30 to 40 minutes for all of them
on one core; `figs/dbn_gifs/jobs.txt` lists the 200 runs for running them in parallel.

## 7. Caveats

- **Switches before the fix are superseded.** The first Switches runs (full state, 1a,
  Llama 1b and 1d) had the action-lifting bug (section 1.0): success 0, return -50 in every
  run. They are kept in `superseded_action_lifting/` (both folders), marked "action-lifting
  bug, superseded", and used in no table above. Switches success is at most about
  0.7^3 = 0.343, as a locked switch never turns on.
- **1g Taxi was rerun.** The first 30 Taxi 1g runs evaluated every 20,000 steps instead of
  1b's 5,000. They are kept in `superseded_1g_eval_interval/`; the rerun evaluates every
  5,000 steps. Training is the same either way (next point); only the evaluation sample
  differs.
- **Evaluation noise.** Evaluation has its own random generator (seeded from the run seed)
  and never draws from the training generator: training is identical whatever the
  interval (`diagnosis/eval_interval.txt`: the same Q-tables at 100,000 steps; test
  `test_the_evaluation_interval_does_not_change_training`). But the final evaluation's
  episodes depend on how many evaluations came before it. The same kept set, the same
  training, gave 0.95 in one run and 1.0 in the other (a 1g Taxi run, superseded vs rerun).
  With 20 to 200 evaluation episodes,
  differences of one or two episodes (0.05 at 20 episodes) are noise.
- **1c rests on one tie.** 49 of the 50 runs met no non-singleton conflict set, so 1c ran as 1b.
- **What "missing" leaves out.** "Missing" counts needed edges between DBN predicates into
  the reward, termination or a kept predicate. It does not count a missing other-object
  predicate (not a node of the DBN; the simulator check cannot name one), edges into
  predicates that are not compared, or edges from `action`.
- **Edges added by the edge check** (basis `edge_check_missing`) come from the check of
  each target against its own parents, not from the model test; each also has a
  pair with a singleton conflict set in the round's trajectories (coverage table).
- **1g's starting DBN lists other-object nodes.** 1g starts from `make_dbn` over the
  operator's full node set, which lists nodes about other objects (`held(Q)`,
  `at(Q,Location)`), with no edges; the LLM conditions use the node set without them. No
  1g run added an edge to or from such a node (0 of 90 candidates), so no result changes.
