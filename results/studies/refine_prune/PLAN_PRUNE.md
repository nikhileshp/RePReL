# Does pruning alone save the LLM rounds?

Written before any run. Question (Nick, Dec 28): are more rounds needed with or without pruning? The
first test (`PLAN.md`) showed the abstraction of Refine and Prune together, or nothing.

**New side, `refine`:** the prompt shows the abstraction of Refine without the removal of
never-optimal actions. Every other step is the same, including the predicates added until the
abstraction is a*-irrelevant, where a domain uses that test. The paragraph has no list of
never-optimal actions and does not mention pruning. All else is as in `PLAN.md`: Haiku, 3 rounds of 4
candidates, every legal action in the data, the same scores and pick.

**Operators:** the ten where Prune removes an action: Taxi pickup and drop, Blocksworld clear and
put_on, MiniGrid unlock, Dungeon World attack_enemy, Craft World go_to, Gold Miner get, reach and
mine. In the other nine it removes nothing, so pruning cannot make a difference there. Nine runs per
operator (270 calls), against the five saved runs each of `with` (Refine and Prune) and `without`
(neither), which were made on the same day.

**Measures**, averaged over the ten operators:

1. rounds until the first safe candidate, counted as 4 if there is none in three
2. share of runs whose pick is safe on the training data
3. share of training states without a shared optimal action, of the pick

Difference = Refine and Prune - Refine alone, with a 97.5% interval from resampling runs within each
operator. *Pruning saves rounds* if the interval of measure 1 is entirely below 0, *costs rounds* if
it is entirely above 0, and otherwise the test does not show a difference. Measures 2 and 3 are read
the same way and reported next to it. Refine alone against neither is reported too.

Limits known in advance: most runs find no safe candidate in three rounds, so the test says little
about how many rounds are needed in the end. Success on the whole task is not measured.
