# Does the LLM propose features that carry over better when told what changes on larger maps?

Written before any LLM run. Question (Nick, Dec 28): tell the LLM that the test maps are of larger
sizes, not which sizes, and which values the states could take there.

## Two prompts

- `exact`: the prompt so far. It names the test sizes and allows coordinate differences without a cap.
- `larger`: four changes.
  1. "Test: maps larger than every training map" (CraftWorld: "with more objects") instead of the sizes.
  2. A paragraph with the values in the training data that grow with the map (rows, columns,
     differences, number of objects) and those that do not. It says that the agent fails in an
     abstract state that never occurred in training, through a new value or a new combination.
  3. Differences and distances must be capped at a value that the training data reach.
  4. For every earlier candidate: the share of the states on the largest training maps whose abstract
     state never occurs on the smaller training maps, and which features take a new value there. It
     needs no Q-value and no map outside the training set.

Same on both sides: Haiku, 3 rounds of 4 candidates, the refined abstraction in the prompt, training
data, scores, counterexamples and their order. Both sides run at the same time.

**Operators:** Gold Miner get, reach, mine; CraftWorld pick, go_to. Five runs per side (150 calls).
The runs start when the refined abstractions with lifted action predicates are ready.

**Pick of a run:** the rule so far: safe with the smallest mean Q-value error; without a safe
candidate, the smallest share of training states without a shared optimal action.

## Measures and rule

1. zero-shot success on the whole task (mean over the two domains)
2. few-shot success on the whole task, 50,000 steps
3. unseen states: over the states on fewest-step plans of the test tasks, the share whose abstract
   state never occurs in training (mean over the five operators)

Difference = larger - exact, with a 97.5% interval from resampling runs within each domain or
operator.

- *The new prompt helps* if the interval of measure 1 is entirely above 0 and that of measure 2 is
  not entirely below 0. It then goes into the full rerun.
- *It does not help* if the interval of measure 1 is entirely below 0, or that of measure 2 is.
- *Undecided* otherwise. Then five more runs per side, once, and the same rule on all ten. If still
  undecided, the report says that the prompt is not shown to raise success, whatever measure 3 says.

Safety on the training data and the number of abstract states are reported but do not decide.

**Three picks.** The rule above is applied to the picks of each of three rules, to both sides:

1. the rule so far;
2. the smallest share of new abstract states (point 4), then the rule so far;
3. the fewest abstract states, then the rule so far.

This separates what the LLM proposes from what we pick. The verdict on the prompt is the one under
the pick rule that the method uses. That is rule 1 today, and Nick decides whether it changes.

## Known before the runs

From the saved picks of `refine_prune` (ten per operator), on the same test tasks:

- Of the states with an unseen abstract state, 84% in Gold Miner and 98% in CraftWorld are new
  combinations of values that each occurred in training. Haiku already caps most differences. So
  change 3 alone can do little, and changes 2 and 4 speak about combinations. This was seen on the
  test maps, so the emphasis on combinations is not blind to them.
- Over all saved candidates, the number of point 4 orders them much as their unseen share on the test
  maps does (rank correlation .92 pick, .85 go_to, .81 get, .82 mine, .56 reach). The number of
  abstract states does about as well (.89, .87, .82, .84, .68).
- Candidates with fewer unseen states have more training states without a shared optimal action
  (rank correlation -.33 to -.67). The new prompt may therefore make picks less safe.
- Success differs a lot between runs of one side, so five runs can only show a large effect.
- The three pick rules on those saved runs (no LLM calls, mean of ten runs; seen before the runs of
  this study, and the reason why rule 2 is in the plan):

  | pick | CraftWorld zero-shot / few-shot | Gold Miner zero-shot / few-shot |
  |---|---|---|
  | rule so far | .24 / .82 | .06 / .19 |
  | smallest share of new abstract states | .89 / .80 | .64 / not run yet |
  | fewest abstract states | .85 / .73 | .53 / not run yet |

  *Correction, December 28, 2026, after the runs:* CraftWorld's "fewest abstract states" is .88 / .77
  (.879 / .768) by the rule as stated. In one saved run (`with`, run 3) several candidates have
  equally few states. The numbers above took the first one proposed; the rule breaks ties by the
  rule so far.

  Random actions reach 0 in both domains. MiniGrid has not been looked at: `repick minigrid` is the
  test of rule 2 on a domain that did not suggest it. Dungeon World trains on one room size, so rule
  2 cannot be computed there.
- The refined abstractions are those of `action_predicates` (lifted action predicates), so the side
  `exact` differs from the saved runs in that paragraph.
