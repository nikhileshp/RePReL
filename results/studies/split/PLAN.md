# Splitting an abstract state only where learning shows an error: plan (draft, nothing has run)

Written December 30, 2026. Nick, 23:34 UTC: "Like cat rl. Maybe you should only split a coarse abstraction
depending on error". No LLM call. Starts only when Nick agrees.

**Idea.** CAT+RL (Dadvar, Nayyar, Srivastava, UAI 2023) starts from a coarse abstraction and refines an abstract
state while learning if its TD errors vary a lot; it splits ranges of state variables. Here the start is
the LLM's or D2L's abstraction from the small maps, and a split adds a lifted feature, so that the result can
still be used on other maps.

**Problem to check first.** States at different distances have different values but the same best action. Their
errors vary without any need for a split. So two criteria are compared:
- `error`: the spread of the TD errors of an abstract state and action, as in CAT+RL.
- `error+policy`: the same, but a split is made only if the parts then prefer different abstract actions.

**Steps.**
1. *Does the error find the right place?* CraftWorld, "through", validation picks, 5 runs, learning on the larger
   validation maps with the seeds 800 to 803. Rank the abstract states by the spread of their errors, and
   compare with the states in which the policy loops. No split yet.
2. *Split.* The abstract state with the largest error gets one more feature; at most 5 splits per operator. Features:
   those of all saved LLM candidates of the same operator and version, and D2L's saved pool for D2L. The
   feature is the one that lowers the spread most (`error`), or most among those that change the best action
   (`error+policy`). The two parts start from the values of the old state. Learning goes on in the abstract
   table.
3. *Keep it or not.* The refined abstraction is kept if its success on the original validation maps is higher
   (two decimals), else the old one stays.
4. *Test.* Zero-shot and learning on the "new" test maps, next to the unsplit abstraction; number of abstract
   states; all grid domains, all results reported.

The failures and errors come from the validation maps only, never from "new" or "fresh" maps. If "through"
features cannot express the difference (a blocked way), that is a result: then the error finds the place, but
the feature has to come from the LLM or from "around".
