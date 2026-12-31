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

## Already seen, December 30 (no part of this plan has run)

**On hold.** Whether splitting is tested at all is decided after the results of `no_loops` (feedback about loops).

**A pilot by another Claude session, reported by it at 23:37 UTC, not run or checked here.** CraftWorld,
"through", LLM runs 0 to 3, new validation maps 10x10, 12x12 and 14x14, zero-shot. Splits were chosen on the
training states from the LLM's saved features, up to 40. Mean success .90 before; .75 with splits by the lost
value of the shared action; .74 with splits by the spread of the Q-values. In `pick`, the lost-value split
found nothing useful in runs 1 to 3. So splitting with the saved features, chosen on the small training
maps, made the abstraction worse. The plan above differs in where the errors come from (learning on larger
maps) and in keeping a split only if the validation maps improve; it uses the same features.

**The saved features cannot express the cause of the loops.** 1,298 states of the validation maps with the seeds
800 to 803, `pick`, object at least two cells away; "blocked" = no free step comes closer (2.7% of them). Of
the 53 different state features in the LLM's saved answers for `pick`, the best one alone explains 33% of
the entropy of "blocked" (number of blocked neighbor cells), the next kind 28% (which directions are free).

**Idea, instead of or before new LLM calls:** combine facts that are there already by fixed rules, for all
methods alike. For the loops: "there is a free neighbor cell that is closer to the object", from the free
cells and the distance.

**Comparison, if it is run:** the unchanged abstraction; feedback about loops (A); splitting (B); A, then B.

**Where to split (Nick, 23:41 UTC: worst state, largest value difference, or smallest loop?).** Proposed: the
abstract state that is part of the final loop of most failed runs; ties by the largest lost value of the
shared action; the question is the one that lowers that loss most; every split is checked on the
validation maps and undone if success does not rise. If this is run, the three criteria are compared.
Seen for this proposal: CraftWorld, "through", validation maps with the seeds 800 to 803, zero-shot, 5 LLM runs,
900 episodes each: 82 to 97 fail, all in loops of 2 to 4 ground states, so the size hardly differs. In
four runs one abstract state of `go_to` is in 65 to 77% of the final loops, in the fifth two states.

**CAT+RL in detail** (arXiv 2210.01955, read December 30; the UAI 2023 version was not compared). One abstract
state at first; Q-learning over abstract states; every 100 episodes, if recent success is below .8, the
policy is fixed for 100 episodes and all Q-values are logged; the abstract states with the largest normalized
standard deviation (k-means into stable and unstable) are split, at most 1 to 20 per phase; the range of the
variable that lowers the spread of the ground Q-values most is cut into equal parts, or all variables at once.
No check that a split helped, no merging, no transfer to other maps is described. So the criterion there is the
spread of the values, not of the TD errors as written above. Taken over from it, if this is run: refine only
while success is below a fixed level.

## The goal, as Nick put it (December 30, 23:42 UTC)

"We want to find the smallest set of splits that would lead us to a safe policy (one that reaches the goal from
all possible states)". This replaces the greedy criteria above as the definition; they remain as fast
approximations. To avoid two meanings of "safe" (pi* safety is about shared optimal actions), the text says
**goal-reaching**.

**Problem.** Given an abstraction, a set of yes/no questions, and the training transitions of one operator: ask
the fewest questions, each only inside one abstract state, so that a policy on the refined abstraction reaches
the goal from every training state from which it can be reached. All ground actions behind a chosen abstract
action must work, since one of them is drawn at random.

**What is known already** (`validation/goal_reaching`, 955 saved candidates, reaching the goal within twice the
fewest steps, which is stricter than reaching it at all): for all five picks of every operator in CraftWorld,
MiniGrid, Dungeon World and Box World, and of `get` and `mine` in Gold Miner, it is proven that no policy
on the abstraction does it. All five picks have one in Taxi, Office (old rules) and `reach` in Gold Miner.
So in most operators another policy is not enough, the abstraction has to change.

**Method.** (1) Test whether some policy is goal-reaching. (2) If not, find the fewest questions with a solver;
the condition and most of the code are those of D2L with slack, which selects features from nothing
(`d2l_slack.py`). Here the search starts from the LLM's or D2L's abstraction and may refine single abstract
states. (3) If the solver is too slow, split greedily where most states fail, then remove every split that is
not needed. (4) If no set of questions is enough, report the states that are left: they need a new feature.
**Limit:** proven only for the training states; larger maps are measured, not guaranteed.

## Definitions (Nick, December 30, 23:44 UTC: "We need to define it")

One operator; S its ground states, G its goal states, S+ the states from which G can be reached. phi maps a
ground state to an abstract state, psi(s, a) a ground action to an abstract action. An abstract policy pi
chooses one abstract action pi(x) for every abstract state x. It is carried out by drawing one of the ground
actions a with psi(s, a) = pi(phi(s)) at random; if there is none, the agent has failed.

- **pi\*-safe** (as so far): for every x there is one abstract action b, available in all s with phi(s) = x, such
  that every ground action behind b is optimal in every such s. (Close to pi\*-irrelevance, Li, Walsh and Littman
  2006, with actions abstracted too.)
- **Proper policy:** from every s in S+, pi reaches G with probability 1. The usual term for stochastic shortest
  path problems (Bertsekas and Tsitsiklis 1991); in planning, a strong cyclic solution.
- **Proper abstraction:** (phi, psi) is proper if some abstract policy on it is proper. Our term; no earlier use
  of it was found in a quick search. It replaces "goal-reaching" above. It is about the ground states: a
  policy that is proper only in an abstract model is not enough.
- **Check on finite data:** pi is proper if and only if from every state that it can visit from S+, G can still be
  reached by following pi. So: no trap, that is no loop that no draw ever leaves, no wrong end, no state
  without the action. This is the test of `no_loops` since 22:00 UTC, for one given policy.
- **pi\*-safe implies proper** in our domains (deterministic, every step costs): each step is on a shortest
  path. The reverse is false: a detour that still arrives is proper but not pi\*-safe.
- **delta-proper:** proper, and never more than delta times the fewest steps. `goal_reaching` tests delta = 2.
- **Smallest proper refinement:** among all proper (phi', psi) in which phi' splits abstract states of phi, one with
  the fewest abstract states.

## Literature for the definitions (December 30; to be checked again before it is cited in the paper)

Read (HTML versions):
- Frances, Bonet, Geffner, AAAI 2021, arXiv 2101.00692 (D2L): a policy solves a class if in every instance all
  maximal trajectories end in a goal (Def. 5). Appendix B: their theory is satisfiable iff a policy over the
  features solves the training instances from every state that is not a dead end. Minimized: the summed size of
  the selected features, from an empty set. This is the nearest to our goal.
- Bonet, Geffner, arXiv 2509.02794 (KR 2025 proceedings): a policy is **closed** (in every alive state it reaches it
  has a transition), **safe** (it reaches no dead end), **acyclic**; Theorem 1: it solves P iff it is all three.
- Bonet, De Giacomo, Geffner, Rubin, IJCAI 2017, arXiv 1909.12135: fair and strong cyclic solutions of a
  non-deterministic abstraction; a fair solution of the abstraction solves a concrete problem if its fair
  trajectories there are finite (Theorem 4).
- Drexler, Fritzsche, Musayev, Staahlberg, arXiv 2612.08961: LLM writes a policy, counterexamples are states without
  an action and cycles without a goal. Related to `no_loops`.
- Mustakim, Lehnert, arXiv 2605.20272: small abstract state spaces and larger tasks; bounds on the value, no
  condition about reaching the goal.
Only from secondary sources: "proper policy" (Bertsekas and Tsitsiklis 1991); NP-hardness of the best memoryless policy
(Littman 1994), which suggests that our smallest refinement is hard to find too; pi*-irrelevance (Li et al. 2006).
Not readable: Kloessner and Hoffmann, SoCS 2021 (abstractions of stochastic shortest path problems).

**Consequences.** (1) In this literature "safe" means "reaches no dead end". Our "pi*-safe" means something else, so
the paper should not say "safe" for it; "pi*-consistent" would avoid the clash (a proposal). (2) Proper = closed,
safe in their sense, and every loop is left with probability 1; "acyclic" is stricter. (3) No paper read here
defines the smallest refinement of a given abstraction that is proper. That is not a proof that none exists.

## Literature, second and thorough check (December 30; replaces what the first check says about names and novelty)

**Read in the original:**
- Li, Walsh, Littman 2006, Sec. 3.3, type 5: a **pi\*-irrelevance** abstraction is one in which every abstract class
  has an action that is optimal for all states of the class. That IS our pi\*-safety on states; ours also
  abstracts actions. So the established name is used, not "pi\*-safe" and not the "pi\*-consistent" proposed above.
- Andre, Russell, AAAI 2002: an abstraction is **safe** if optimal solutions of the abstract space are optimal in the
  original one (they credit Amarel 1968). Haslum 2007 (slides read): abstracting a variable away is safe if every
  abstract solution can be refined. Bonet, Geffner 2025: a policy is safe if it reaches no dead end. Three meanings,
  none exactly ours: avoid the word.
- Bertsekas, arXiv 1711.10129: **proper** policies reach the end state in a finite expected number of steps.
  Cohen et al., arXiv 2002.09869, Def. 1: with probability 1 from any state. In finite problems the same.
- Kloessner, Hoffmann, SoCS 2021: searched by terms; no abstraction is called proper there.
**Quoted by a search result from the working paper of 1988/1990 (LIDS-P-1815):** Bertsekas and Tsitsiklis define a
proper stationary policy as one that leads to the destination with probability one from every initial node.

**Nearest to our goal, missed in the first check:**
- **Chatterjee, Chmelik, Topcu, "Sensor Synthesis for POMDPs with Reachability Objectives", ICAPS 2018, arXiv
  1710.00675.** Given a partly defined observation function, add at most nu observations so that a policy with
  at most mu memory states reaches the target with probability 1 (Problem 1). NP-complete for fixed bounds
  (Theorem 1), solved with a SAT encoding. An abstraction is an observation function, so with mu = 1 this is
  close to "the fewest splits for a proper policy".
- Konsta, Lluch Lafuente, Matheja, arXiv 2405.10768: the fewest observations that keep the optimal expected reward;
  NP-complete for positional deterministic strategies.
- Frances, Bonet, Geffner, AAAI 2021 (D2L): the cheapest features for a policy that solves all training instances.

**So the plain problem, fewest observations for a sure policy, is not new.** What none of these three has
together: a start from a given (LLM) abstraction that is refined; splits by relational features shared by all
instances, so that the result is used on larger ones; abstract actions; success from every state from which
the goal can be reached (the sensor paper: from the initial state). D2L has shared features and all states, but
no given start. Their SAT encodings are candidates for our solver step. NP-completeness of ours is likely, not proven.

**Names now:** pi\*-irrelevance (with abstract actions); proper policy; a **goal-reaching** abstraction admits a
proper policy. "Goal-reaching policy" is used in goal-conditioned RL for policies that reach given goals, so the
definition has to stand next to the name.

**Names, simplified (Nick, December 30, 23:56 UTC: "Admits a proper policy is basically goal-reaching policy").** One
word for both: a **goal-reaching policy** (the literature's proper policy, cited once) reaches the goal with
probability 1 from every state from which it can be reached; a **goal-reaching abstraction** has at least one
such policy, not necessarily the one we run. If only ours fails, another policy is enough; if none exists, the
abstraction has to be split.

**Names, final proposal (checked December 30, 23:58 UTC; replaces the paragraph above).** Policy: **proper**.
"Goal-reaching policy" is common in RL for a policy trained to reach goals, without a guarantee (e.g. Zhai et al.,
JAIR 2022). Abstraction: **goal-reaching** if at least one policy on it is proper; no established use found. Not
"admissible abstraction": Vega-Brown and Roy, IJCAI 2018 (arXiv 1806.00805) use it for valid cost bounds, and
admissible heuristics are often built from abstractions. We restrict "from every state" to the states from which
the goal can be reached, which differs from the usual definition and has to be said.

**For which instances? (Nick, December 31, 00:04 UTC).** The definition is relative to a set MM of instances of the
relational MDP: an abstraction is **goal-reaching on MM** if there is ONE abstract policy that is proper in every
instance of MM (exists a policy, for all instances; not a policy per instance). MM = training instances: checked, and
the splits are chosen for it. MM = unseen larger instances: measured as success. MM = all instances: the aim, only
with a proof, e.g. a distance that every step lowers. `goal_reaching` takes all training instances of an operator
together, one operator at a time, within twice the fewest steps. A failure there is a failure for all instances too.
