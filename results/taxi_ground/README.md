# Exact check of the hand-written Taxi abstraction for `pickup(P)`

Plan step C1. The subtask `pickup(P)` is solved exactly (every state listed, value iteration,
no sampling) and the hand-written D-FOCI key is compared with the solution.

**Setting.** `eight` layout, 2 passengers, discount 0.99, key = D-FOCI (`reprel/dfoci/taxi.yaml`).
A *cell* is a (key, action) pair over the states in which the operator's precondition holds;
it is *violating* when its member states do not all give the same subtask reward, the same
ending and the same next key. An *exception pair* is a (state, action) member of a violating
cell whose step affects the other passenger: `away` when the taxi is not on P's cell, `tie`
when it is (the other passenger boards because it has the lower number).

**Command** (one folder per row group; each folder has `ground.json` and the run log):

```bash
uv run python -m reprel.scripts.ground_check --config reprel/configs/taxi_ground.yaml \
    --operator pickup --out results/taxi_ground/<shared|distinct>_tr<10|11|20> \
    --set domain.distinct_pickups=<false|true> agent.terminal_reward=<10.0|11.0|20.0>
```

## Terminal reward 11 (failure pays -11)

| depots | instance | subtask reward | fail on precondition break | violating cells (in scope / all reachable) of 1320 | exception pairs: away | of which optimal | exception pairs: tie | of which optimal | smallest margin | greedy policy on the key optimal |
|---|---|---|---|---|---|---|---|---|---|---|
| distinct | p1, p2 | env | no (today's default) | 12 / 32 | 108 | **108** | 0 | 0 | 0.000 | **no** |
| distinct | p1, p2 | env | yes | 12 / 12 | 108 | 0 | 0 | 0 | 1.268 | yes |
| distinct | p1, p2 | intrinsic | no | 0 / 4 | 0 | 0 | 0 | 0 | n/a | yes |
| distinct | p1, p2 | intrinsic | yes | 12 / 12 | 108 | 0 | 0 | 0 | 0.182 | yes |
| shared | p1 | env | no | 12 / 32 | 108 | **108** | 0 | 0 | 0.000 | **no** |
| shared | p2 | env | no | 16 / 32 | 108 | **108** | 36 | 0 | 0.000 | **no** |
| shared | p1 | env | yes | 12 / 12 | 108 | 0 | 0 | 0 | 1.268 | yes |
| shared | p2 | env | yes | 16 / 16 | 108 | 0 | 36 | 0 | 0.000 | yes |
| shared | p1 | intrinsic | no | 0 / 4 | 0 | 0 | 0 | 0 | n/a | yes |
| shared | p2 | intrinsic | no | 4 / 4 | 0 | 0 | 36 | 0 | 0.000 | yes |
| shared | p1 | intrinsic | yes | 12 / 12 | 108 | 0 | 0 | 0 | 0.182 | yes |
| shared | p2 | intrinsic | yes | 16 / 16 | 108 | 0 | 36 | 0 | 0.000 | yes |

"Optimal" is counted over states from which `pickup(P)` can be completed without a step that
affects the other passenger. "Greedy policy optimal" is checked on those states too.

## Effect of the terminal reward (environment reward, failure on)

| terminal reward | away pairs optimal | smallest margin (distinct depots) |
|---|---|---|
| 10 | 0 of 108 | 1.260 |
| 11 | 0 of 108 | 1.268 |
| 20 | 0 of 108 | 1.347 |

## What the numbers say

1. **The hand-written key is not model-irrelevant**: 12 of 1320 cells are violating (16 for
   `pickup(p2)` when depots may be shared). This agrees with the earlier probe (11 to 26 cells).
2. **Under today's default, the wrong pickup is an optimal action.** With the environment
   reward and no failure termination, all 108 `away` pairs are best actions of the subtask:
   boarding the other passenger pays +10 and costs the subtask nothing. Acting greedily on
   the key is then not optimal for the subtask. This is a property of the subtask as RePReL
   defines it, not of the abstraction.
   The wrong pickup is *strictly* the best action there, not tied with another
   (`wrong_pickup_values.txt`, from `scripts/print_wrong_pickup_values.py`, terminal reward
   10): in all 216 such (state, pickup) pairs over the two instances it beats every other
   action, by at least 0.495. The "smallest margin 0.000" in the table is the amount by which
   an exception action *loses* to the best action, which is zero when it is the best; it does
   not mean a tie. In the state printed in that file, the optimal continuation of
   `pickup(p1)` after boarding p2 is to drive p2 to its destination, drop it (+20), and only
   then go and pick up p1: 24 steps, value 41.28. The next-best first actions (north or
   west, into a wall) are worth 40.77 because the pickup is then taken one step later.
3. **Failure termination removes that.** With the subtask ending as failed when another
   passenger boards, none of the 108 `away` pairs is optimal, under either reward, and the
   greedy policy on the key is optimal. The margin is 1.27 with the environment reward and
   0.18 with the intrinsic reward. The terminal reward hardly matters (10, 11 and 20 give the
   same picture), so the claim does not rest on the choice of 11.
4. **It is the failure termination, not the intrinsic reward, that does the work.** The
   intrinsic reward without failure termination shows no violating cell *in scope*, but that
   is because the states after a wrong pickup lie outside the operator's precondition and are
   not counted; counted over all reachable states there are violating cells (the "all
   reachable" column), and the subtask cannot complete from them.
5. **The tie exists only for the higher-numbered passenger with shared depots** (36 pairs for
   `pickup(p2)`, none for `pickup(p1)`, none with distinct depots). The "of which optimal"
   column counts only states from which `pickup(p2)` can still be completed, and tie states
   are not among them, hence the 0. That 0 must not be read as "never a best action": in a
   tie state pressing pickup is as good as anything else there, because nothing can complete
   the subtask (the `ground.json` files written since record this as a third count per kind,
   "best in its own state"). The cost of the tie is that the *correct* action (pickup on P's
   cell) shares a cell with these states, so its learned value mixes success and failure;
   that is the margin of 0.000. Under the index-ordered planner these states do not occur,
   because `p1` is delivered before `pickup(p2)` runs.

## Consequence for the claims (plan, C1 table)

None of the three rows of the plan's decision table matches exactly. What holds for Taxi:
*with failure on precondition break, no exception action is optimal under either subtask
reward; without it, under the environment reward, every `away` exception action is optimal.*
So the statement about harmless exceptions should be conditioned on failure termination, and
the intrinsic reward is an ablation, not a requirement.

## Limits

- Two passengers on one layout. Three passengers on `eight` exceed what the solver handles in
  reasonable time; the `five` layout would allow it.
- The solver values one subtask in isolation: completing or failing it ends the calculation.
  "Optimal" means optimal for that subtask, which is what RePReL's learners optimise, not
  optimal for the whole task.
