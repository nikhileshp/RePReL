# Edit the best abstraction instead of writing new ones

Written Dec 31, 2026, before any of the new LLM calls. Nick chose "Box World, 45 calls" (06:01 UTC). Nick's version, with the reasons:
https://claude.ai/artifact/4FhaWTHympP7zdRuAzFnbG

**Question.** Does the loop get better if each round edits the best candidate? In the saved no-loops runs of Box World's unlock, 12 of 20
candidates of round 2 have no loop on the training data, but only 4 of 20 in round 3. The prompt shows the loops of the best candidate
that has any, so after a success it shows an older, worse one.

**Sides**, `boxworld/unlock`, "through", rounds 2 and 3, 4 candidates each, the same round 1 for all sides of a run, Haiku:

- *edit*: the code of the best candidate, its loops, up to three states of earlier counterexamples that it solves, and "exactly one
  change". Best = smallest share of training states with a loop or failure, then fewest abstract states, then the earlier one.
  Code rejects a version with an error, with more than one changed feature, without a change, or that loops or fails again from the first
  state of an earlier counterexample that the best solves. A rejected version is never the best or the pick.
- *loops*: `same_no_loops`, unchanged. *fresh*: the prompt of round 1 again, word for word.

Loops count from every training state on all sides, as in the saved runs, not only where training plans begin (Nick's rule since 05:21 UTC),
so that one thing changes at a time.

**Runs and calls.** Runs 0 to 4 are saved (only *edit* is new: 10 calls); runs 5 to 9 are new (round 1: 5, *edit* 10, *loops* 10, *fresh* 10).
45 calls, repeats included; the script stops there. A run that is not complete on all sides is left out and reported.

**Main measure.** Mean success of the four candidates of round 3 on the validation maps ("eight few", normal step limit). A crashed candidate
counts as 0, and so does an exact copy of the best candidate, since it is not a new one.
**Editing helps** only if edit minus loops and edit minus fresh are both at least +.10 with a 95% interval above 0 (runs resampled,
the sides of a run kept together). Otherwise the text says that no gain was shown and the method stays as it is.

**Also reported:** the five new runs alone (the saved ones were known); candidates without loops per round; reasons for rejection; success of
the pick of all rounds on the validation maps.

**Limits.** One operator. The code, the single change and the old counterexamples are tested together. An edit inherits what works, so a
better mean alone does not mean a better final pick; the pick is reported next to it.
