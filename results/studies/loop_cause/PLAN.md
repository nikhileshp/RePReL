# No loops feedback that also shows the cause of a loop

Nick, December 31, 2026, 03:25 UTC (card "Test feedback that shows the cause of a loop?"): "Dungeon World first, 20 calls".
Written before any call.

**Why.** `studies/no_loops/dungeon_diagnosis`: the bad candidates of `attack_enemy` merge calm states with the few in which another
enemy is about to strike and defending is right. The feedback shows the calm state in which the agent defends forever, not the states
that make `defend` look good.

**Change.** Everything stays as in `studies/no_loops` (round 1 shared, rounds 2 and 3 asked again, 4 candidates, same model, goal,
ranking). After each shown loop the prompt adds the two mean Q-values that decide the action and one more training state of the same
abstract state: the one in which the taken abstract action is optimal, the other is not, and the gap is largest; if there is none, the
one in which the abstract action that would be right in the loop is worst. The rule names no domain fact. Code: `same_no_loops.cause`,
`same_cause.py`. Two operators x 5 runs x 2 rounds = 20 Haiku calls, no repeats.

**Main check** (`attack_enemy`, rounds 2 and 3, 40 candidates, good = at least .98 on the validation maps, a crash counts as not good).
Known before: 23 good without feedback, 13 with pi* feedback, 10 with no loops feedback. The new feedback **helps** if more than 23 are
good and at least 4 of the 5 runs have a good one in rounds 2 and 3. If only one of the two holds the result is **open**, else it does
**not help**. Only if it helps are all seven domains proposed to Nick (160 calls, a new approval).

**Also reported:** `get_key_in_door` the same way, how many candidates look at the other enemies, abstract states, and the whole task on
the fresh maps with the usual pick, next to none .83, pi* .84, no loops .73.

**Limits.** The idea comes from this domain and its failures, so a gain here is a first sign and no result for the paper. Candidates of one
answer depend on each other. The prompt gets longer, so length changes together with the cause.
