# Baseline refinement loop on Office World

Plan step B2. The automatic add-and-prune loop (`reprel/verification/refine.py`) on Office
World with the settings of `reprel/configs/office_verify.yaml`: 600 pairs per verifier call,
terminal reward 100, policy `never`, verifier seeds 0 to 4. Two subtask rewards: the
environment's (`env`) and a fixed step cost of -1 (`intrinsic`); the terminal reward is added
in both. Tasks `deliver_both` (operators `pickup` and `deliver`) and `visit_abcd` (`pickup`
only; its plans never contain `deliver`). Starts: nothing, the hand-written DBN
(`Generate/dbn/office/`, same content as the hand-written D-FOCI), every node.

Commands: `bash scripts/run_office_refine_seeds.sh`, then
`uv run python scripts/summarise_office_refine_seeds.py`. The 90 run folders are in
`outputs/office_refine_seeds/` (not in the repository).

## What Part A needed

Compared between the tags `end-of-b1` and the end of B2
(`git diff end-of-b1 HEAD -- reprel/verification reprel/abstraction reprel/execution
reprel/planning reprel/core reprel/logging reprel/config.py reprel/scripts`):

| file | change | why |
|---|---|---|
| `reprel/scripts/common.py` | planner lookup for `office` and `boxworld` kept beside the registry fallback; `exclude` passed to the full-state abstraction | conflict resolution when merging `feature/m6-office` |
| `reprel/abstraction/none.py` | `exclude` option | came with `feature/m6-office` (Box World) |
| `reprel/execution/options.py` | HRL meta-controller refactor | came with `feature/m6-office` |

Nothing in `reprel/verification/`, the node generator, the DBN code, the executor or the
planner interface was changed to make Office run. Office itself supplies
`reprel/domains/office_adapter.py`, `static_predicates` on the domain, three text files and
two DBN files.

That the code ran unchanged does not mean its answers are right on Office. The first finding
below is a defect of Part A that Taxi did not expose and that is **not fixed**.

## Table (verifier seeds 0 to 4)

| task | operator | subtask reward | start | verifier calls: mean (min to max) | simulator steps: mean (min to max) | passed | final kept set | same set for all seeds | same partition as D-FOCI | orders discarded |
|---|---|---|---|---|---|---|---|---|---|---|
| deliver_both | pickup | env | empty | 7.0 (5 to 9) | 52,696 (50,128 to 58,350) | 2 of 5 | at(agent,Location), delivered(X) [seeds [0]]; at(agent,Location) [seeds [1, 2, 3, 4]] | NO | 0 of 5 | seed 1: generation; seed 1: reverse; seed 1: shuffle_1; seed 2: generation; seed 2: reverse; seed 2: shuffle_1; seed 4: generation; seed 4: reverse; seed 4: shuffle_1 |
| deliver_both | pickup | env | dbn | 12.6 (10 to 16) | 58,199 (53,484 to 67,179) | 2 of 5 | at(agent,Location), delivered(X) [seeds [0]]; at(agent,Location) [seeds [1, 2, 3, 4]] | NO | 0 of 5 | seed 1: generation; seed 1: reverse; seed 1: shuffle_1; seed 2: generation; seed 2: reverse; seed 2: shuffle_1; seed 4: generation; seed 4: reverse; seed 4: shuffle_1 |
| deliver_both | pickup | env | all | 23.4 (22 to 25) | 69,204 (65,612 to 74,226) | 5 of 5 | at(agent,Location), delivered(X) [seeds [0, 1, 2, 3, 4]] | yes | 0 of 5 | none |
| deliver_both | pickup | intrinsic | empty | 7.0 (5 to 9) | 50,208 (47,608 to 55,887) | 2 of 5 | at(agent,Location), delivered(X) [seeds [0]]; at(agent,Location) [seeds [1, 2, 3, 4]] | NO | 0 of 5 | seed 1: generation; seed 1: reverse; seed 1: shuffle_1; seed 2: generation; seed 2: reverse; seed 2: shuffle_1; seed 4: generation; seed 4: reverse; seed 4: shuffle_1 |
| deliver_both | pickup | intrinsic | dbn | 12.6 (10 to 16) | 54,890 (50,712 to 62,992) | 2 of 5 | at(agent,Location), delivered(X) [seeds [0]]; at(agent,Location) [seeds [1, 2, 3, 4]] | NO | 0 of 5 | seed 1: generation; seed 1: reverse; seed 1: shuffle_1; seed 2: generation; seed 2: reverse; seed 2: shuffle_1; seed 4: generation; seed 4: reverse; seed 4: shuffle_1 |
| deliver_both | pickup | intrinsic | all | 23.4 (22 to 25) | 66,684 (64,131 to 69,970) | 5 of 5 | at(agent,Location), delivered(X) [seeds [0, 1, 2, 3, 4]] | yes | 0 of 5 | none |
| deliver_both | deliver | env | empty | 7.8 (7 to 8) | 55,830 (50,942 to 58,431) | 5 of 5 | at(agent,Location), delivered(Q), delivered(X) [seeds [0, 1, 2, 3, 4]] | yes | 0 of 5 | none |
| deliver_both | deliver | env | dbn | 11.0 (11 to 11) | 60,940 (54,990 to 64,259) | 5 of 5 | at(agent,Location), delivered(Q), delivered(X) [seeds [0, 1, 2, 3, 4]] | yes | 0 of 5 | none |
| deliver_both | deliver | env | all | 21.4 (20 to 23) | 62,477 (58,486 to 67,892) | 5 of 5 | at(agent,Location), delivered(Q), delivered(X) [seeds [0, 1, 2, 3, 4]] | yes | 0 of 5 | none |
| deliver_both | deliver | intrinsic | empty | 7.0 (7 to 7) | 50,291 (46,116 to 52,640) | 4 of 5 | at(agent,Location), delivered(X) [seeds [0, 1, 2, 3, 4]] | yes | 5 of 5 | seed 1: generation; seed 1: reverse; seed 1: shuffle_1 |
| deliver_both | deliver | intrinsic | dbn | 9.0 (9 to 9) | 51,646 (47,879 to 54,120) | 4 of 5 | at(agent,Location), delivered(X) [seeds [0, 1, 2, 3, 4]] | yes | 5 of 5 | seed 1: generation; seed 1: reverse; seed 1: shuffle_1 |
| deliver_both | deliver | intrinsic | all | 23.6 (21 to 26) | 66,364 (55,895 to 72,617) | 5 of 5 | at(agent,Location), delivered(X) [seeds [0, 2, 3, 4]]; at(agent,Location), delivered(Q), delivered(X) [seeds [1]] | NO | 4 of 5 | none |
| visit_abcd | pickup | env | empty | 5.6 (5 to 8) | 51,668 (48,155 to 60,367) | 4 of 5 | at(agent,Location) [seeds [0, 2, 3, 4]]; at(agent,Location), with(Q) [seeds [1]] | NO | 0 of 5 | seed 3: generation; seed 3: reverse; seed 3: shuffle_1 |
| visit_abcd | pickup | env | dbn | 11.6 (10 to 14) | 58,163 (53,231 to 64,737) | 3 of 5 | at(agent,Location) [seeds [0, 1, 2, 3, 4]] | yes | 0 of 5 | seed 1: generation; seed 1: reverse; seed 1: shuffle_1; seed 3: generation; seed 3: reverse; seed 3: shuffle_1 |
| visit_abcd | pickup | env | all | 24.2 (23 to 25) | 72,465 (69,557 to 75,223) | 4 of 5 | at(agent,Location) [seeds [0, 1, 2, 4]]; at(agent,Location), delivered(Q) [seeds [3]] | NO | 0 of 5 | seed 1: generation; seed 1: reverse; seed 1: shuffle_1; seed 3: reverse |
| visit_abcd | pickup | intrinsic | empty | 5.0 (5 to 5) | 47,221 (47,030 to 47,386) | 5 of 5 | at(agent,Location) [seeds [0, 1, 2, 3, 4]] | yes | 0 of 5 | none |
| visit_abcd | pickup | intrinsic | dbn | 10.4 (10 to 11) | 51,613 (50,153 to 53,697) | 5 of 5 | at(agent,Location) [seeds [0, 1, 2, 3, 4]] | yes | 0 of 5 | none |
| visit_abcd | pickup | intrinsic | all | 22.8 (21 to 24) | 65,591 (62,829 to 67,398) | 5 of 5 | at(agent,Location) [seeds [0, 1, 2, 3, 4]] | yes | 0 of 5 | none |

"Same partition as D-FOCI" counts the seeds whose final set groups that seed's explored
states exactly as the hand-written D-FOCI key does.

## Findings

1. **The loop drops `at(X,Location)`, and the pass rule does not notice (defect in Part A,
   not fixed).** In all 90 runs `at(X,Location)` is reported `fixed` with 0 contrasted pairs
   and is never in the final set. An item's cell cannot change while one operator instance
   runs, so no pair differs in it. But the Q-table is shared by all instances of an operator:
   with the key `at(agent,Location)` alone, `pickup(mail)` and `pickup(a)` look the same in
   every cell, although they need different actions. The verifier builds its pairs within
   one operator instance (donors come from the same instance), so it never compares two
   instances, and "fixed" is taken as sufficient evidence to prune. Hence "passed" on Office
   says the key is predictable for each instance separately, not for the shared table. This
   is also why no final `pickup` set has D-FOCI's partition. Taxi did not show it because
   there the passenger's cell varies within an instance. What would be needed: pairs across
   instances of the same operator with equal lifted keys, and no pruning of a role node as
   `fixed` when its value differs between instances.
2. **The final set depends on the verifier seed.** For `pickup` on `deliver_both`, starting
   from nothing or the DBN, seed 0 ends at `at(agent,Location)`, `delivered(X)`; seeds 1 to 4
   end at `at(agent,Location)` alone. Of those, seeds 1, 2 and 4 do not pass (`delivered(X)`
   under-sampled: 5 contrasted pairs in the run looked at), and seed 3 passes with
   `delivered(X)` reported `fixed`. Starting from everything, all five seeds keep
   `delivered(X)` and pass. So here the start changes the answer, and a pass (seed 3) can
   rest on a node the exploration never saw vary.
3. **Where `delivered(X)` comes from in `pickup`.** Example (env reward): during
   `pickup(coffee)` with the mail in hand, entering the office pays +100 and ends the episode
   only if the coffee is already delivered. Such a state is legal in the simulator (an item
   can be picked up again after delivery), but the planner never runs `pickup(coffee)` after
   the coffee is delivered. It is reached by perturbation only. The adapter was not changed
   to exclude it.
4. **`deliver` under the environment reward needs another item's flag.** All 15 runs end at
   `at(agent,Location)`, `delivered(X)`, `delivered(Q)`: the +100 on the delivering step
   depends on whether the other item is already delivered. Under the intrinsic reward 14 of
   15 runs end at `at(agent,Location)`, `delivered(X)`, with D-FOCI's partition. This is the
   expected cost of the environment reward, now measured. (`with(X)`, which D-FOCI lists, is
   constant while `deliver(X)` runs and is pruned for that reason.)
5. **`deliver`, intrinsic reward: one seed short of evidence, one seed with an extra node.**
   Seed 1 from nothing and from the DBN does not pass (`delivered(Q)` under-sampled, 4
   contrasted pairs); seed 1 from everything keeps `delivered(Q)`.
6. **`visit_abcd`, environment reward: the goal reward leaks in rarely.** The +100 on the
   last pickup depends on the other places being visited, i.e. on `with(Q)`. One seed finds
   it and keeps `with(Q)`; one finds it, prunes it again and ends unresolved (not passed);
   the others never see it. `delivered(Q)` kept in one run is about states the task cannot
   reach (nothing is delivered in `visit_abcd`); the adapter allows them. Under the intrinsic
   reward all 15 runs end at `at(agent,Location)` and pass, subject to finding 1.
7. **Exceptions.** For `deliver` under the environment reward the loop leaves alone
   violations blamed on `with(Q)` (the agent holding the other item when it enters the
   office, so that both are delivered at once and the goal reward is paid). They are
   classified as effects on another object and not acted on under `never`.
8. **Failure termination never fired**, as expected: no Office precondition mentions another
   item.

## Exact check of the hand-written D-FOCI key

`reprel.scripts.ground_check` with `reprel/configs/office_reprel_dfoci.yaml` on both tasks
(outputs in `results/office_ground/`). Every state is listed and each instance is solved by
value iteration; a cell is a (key, action) pair and is violating when its states do not all
give the same subtask reward, ending and next key. Failure termination makes no difference
to any row, so it is not shown.

| task | instance | subtask reward | violating cells | greedy policy on the key optimal |
|---|---|---|---|---|
| deliver_both | pickup(mail), pickup(coffee) | env | 4 of 428 / 424 | no |
| deliver_both | pickup(mail), pickup(coffee) | intrinsic | 4 of 428 / 424 | no |
| deliver_both | deliver(mail), deliver(coffee) | env | 8 of 856 | no |
| deliver_both | deliver(mail), deliver(coffee) | intrinsic | 0 of 856 | yes |
| visit_abcd | pickup(a) to pickup(d) | env | 4 of 428 | no |
| visit_abcd | pickup(a) to pickup(d) | intrinsic | 0 of 428 | yes |

- The hand-written key is exact for `deliver` on `deliver_both` and for `pickup` on
  `visit_abcd` under the intrinsic reward, and not under the environment reward. This agrees
  with findings 4 and 6.
- `pickup` on `deliver_both` has 4 violating cells under both rewards. What they are has not
  been worked out; the end of the episode on reaching the goal during a pickup is the
  suspected cause, unverified.
- The exact check works per operator instance, like the sampling verifier, so it does not
  speak to finding 1.

## Not done

- The LLM method on Office (plan B2d): no endpoint is configured.
- Policy `always`, names erased, and the per-run comparison file the plan calls
  `results/refine/office.md`; this file and `seed_sweep.md` take its place.
