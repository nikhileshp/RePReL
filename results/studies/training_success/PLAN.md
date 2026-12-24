# Pick by success on the training problems: rule and test, fixed before any test score was seen

Written Dec 24, 2026, after the rule had helped on Blocksworld's test problems (where the idea came
from), before it was tried in any other domain. A comparison only: no current pick changes.

**Rule.** For each proposal run, choose one candidate per operator, together:
1. Start from the run's current picks.
2. Go through the operators in the order of the plan. For each, try every allowed candidate of the
   run with the other operators' picks held fixed. Score = mean over 100 training starts and two
   seeds of 0.99^T, where T is the number of steps in which the whole task is done with the greedy
   policy of the training Q-values (zero-shot rule: an unseen abstract state fails), and 0 if it is
   not done within 300 steps. Take the highest score; scores equal to two decimals are ties, broken
   by the smallest mean Q-value error, then the fewest abstract states.
3. Repeat step 2 until nothing changes, at most three times.
The score needs acting and resetting on the training layouts only, no solver. (The first try on
Blocksworld used "within twice the fewest steps" and only changed put_on; it is run again with
this wording, but Blocksworld does not count as evidence.)

**Compared with** (a) the current picks (safe with the fewest states, else the smallest share of
unsafe training states) and (b) the smallest mean Q-value error, safe or not.

**Domains that count:** Craft World, Gold Miner, Dungeon, Office, MiniGrid; whole task, two test
sets each, the same five proposal runs and five seeds, zero-shot and after 50,000 steps.

**Measure.** Per domain, the mean success over the two test sets and five runs.

**Supported** if, for zero-shot and few-shot averaged, it gains at least .05 over (a) in at least
three of the five domains and loses more than .05 in none.

**Counts against it:**
- a loss of more than .05 against (a) in any domain, zero-shot or few-shot;
- no gain over (b) on average over the five domains: then the cheaper rule (b) does the same;
- the worst of the five runs does not improve in most domains: then it does not fix the failing run;
- training scores that are tied for most candidates: then the rule cannot tell them apart.
