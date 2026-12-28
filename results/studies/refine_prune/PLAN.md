# Does the LLM need the refined and pruned abstraction?

Written before any run. Question (Nick, Dec 28): compare the LLM with and without the pruned
abstraction; without a difference, cut Refine and Prune down or make them a baseline.

**The only difference** between the two sides is one paragraph of the prompt, shown in every round:

- `with`: the state variables, action variables and number of abstract states that Refine and Prune
  end with for this operator, and the abstract actions that are never optimal.
- `without`: the paragraph is missing. Nothing else in the prompt mentions the abstraction.

Same on both sides: Haiku, 3 rounds of 4 candidates, training problems, Q-values, scores and
counterexamples shown, rules on features, ranking in the feedback, every legal action available
(in Taxi the saved runs had the pruned actions removed; here they are not, on either side).
Both sides are run fresh, at the same time: the saved runs used another Haiku version.

**Operators:** 19 in nine domains: Taxi 2, Box World 2, Blocksworld 2, Hanoi 1, MiniGrid 3,
Dungeon World 2, Office 2, Craft World 2, Gold Miner 3. Logistics is left out because every saved
run is safe there, so it cannot show a difference and would only pull the average to zero.
Five runs per side and operator (570 calls).

Taxi also gets a third side, `removed`: the prompt of `with`, and the never-optimal actions are gone
from the training data, as in Taxi's saved runs. It shows whether Prune helps by removing actions
rather than through the prompt. It is reported apart and does not enter the decision.

**Pick of a run** (same rule on both sides, Nick's of Dec 24): the safe candidate with the smallest
mean Q-value error, then fewest abstract states; if none is safe, the smallest share of training
states without a shared optimal action. The rule of the saved results (fewest abstract states) is
reported as a check.

**Measures**

1. share of runs whose pick is safe on the training data (margin .10)
2. share of training states without a shared optimal action, of the pick (margin .02)
3. zero-shot success on the whole task, test problems (margin .10)
4. few-shot success on the whole task, 50,000 steps (margin .10)

Also reported, not decisive: round of the first safe candidate, abstract states, Q-value error.
1 and 2 are averaged over operators, 3 and 4 over domains. Hanoi has no whole-task test and Office
is 0 for every method, so both are left out of 3 and 4.

**Reading the result.** Difference = with - without, with a 97.5% interval from resampling runs
within each operator (measures 3 and 4: within each domain).

- *The steps help* if at least one of the four intervals is entirely on the better side and none is
  entirely on the worse side.
- *No difference* if all four intervals lie within their margins.
- *Undecided* otherwise. Then five more runs per side are added, once, and the same rule is applied
  to all ten. If it is still undecided, the report says that the steps are not shown to help.
