# One test per target with unrolling, against the current test of the whole set

Question (Nick, Jan 1): does Refine with one test per target and unrolling find the same predicates as
the current test of the whole set? No LLM call, and no current code or result was changed.

**Inputs.** The very objects that the current code passes to `abstraction.refine` for the 16 operators of
the seven domains: transitions, candidate predicates, predicates of the planning description. In all 16
the current side gives again the abstraction that stands in the saved prompts (same predicates, same
number of abstract states). Gold Miner uses its sampled transitions, the others every transition.

**Per target.** The targets are the reward, the outcome (goes on, completes, fails) and the next value
of every kept state predicate. Each has its own parents. An action predicate that reads a state predicate
(the move's cell is K's cell) keeps that state predicate. Run twice: with and without "which abstract
actions are applicable" as a further first target. The rule that picks the next predicate, the removal of
never-optimal actions and the last step across maps are those of the current code.

**Result** (`TABLE.md`, one file with all edges per operator)

1. With applicable actions as a target, both tests merge the same states and the same actions in 16 of 16
   operators. The predicates have the same names in 10. In the other 6 the per-target test keeps one or
   two more that the others already determine: `dead(Enemy)` next to `hp(Enemy,Level)`, the walls at the
   taxi next to the whole layout, `at(Key,Location)` next to `at(L,Location)`, and "the move's cell is K's cell".
2. From the reward and the outcome alone, 6 of 16 differ. Both Taxi operators lose the walls (19 of 64
   abstract states unsafe). MiniGrid pickup and unlock and CraftWorld pick end with one abstract state,
   because there the action's name already tells the reward: the action applies only where it works.
   Dungeon get_key_in_door loses `holding(Q)` and stays safe.
3. The current test keeps nothing it does not need in the 14 operators where it explains every transition:
   no smaller subset of its predicates passes (all subsets tried). It could: two predicates that only
   predict each other are never removed if nothing else is missing (`tests/test_per_target.py`).
   CraftWorld pick and Gold Miner mine keep transitions that no candidate explains, on both sides.
4. In the five grid domains both tests compare transitions of one map only, and a last step adds
   predicates until merged states of different maps share an optimal action with the same Q-value. In 11
   of 16 operators it adds one to three of the prompt's predicates. They have no edge.
   Comparing transitions of different maps per target instead, without that step (`across/`), merges the
   same states in 9 of these domains' 12 operators, and differs in MiniGrid pickup, Office deliver and CraftWorld go_to.

**Edges are not always the rule's real cause.** Several predicates can carry the same information on the
training maps, and the test then picks one: the reward of Dungeon attack_enemy gets `at(Key,Location)` and
not `at(E,Location)`.

Repeat: `taxi_exact --wall-layouts 3 --passengers 2`, `bw_exact --set train`, `grid_sampled goldminer`
(get and reach 1,000,000 steps, mine 3,000,000, seed 0), then `per_target <domain> <operator>` and
`per_target across <domain> <operator>` with PYTHONHASHSEED=0, then `per_target table`.
