# Taxi with fuel, and two larger tests for both Taxis

Asked for by Nick on Dec 30: "Add fuel, keep plain Taxi", then a fixed tank in training and other tanks
in validation, and "10x10 with 8 and 20x20 with 4 as well", read as 8 places where passengers wait and
4 passengers. Rules and maps were fixed before any method of the paper was scored on them.

## Rules

Dietterich (2000, Section 6) describes the fuel: a move uses one unit and a station fills the tank.
Our choices:

- Refueling happens inside `pickup(P)` and `drop(P)`. As an operator of its own only the planner's
  work would be harder.
- The task is lost as soon as the fuel does not cover the drive to the station. If only an empty tank
  were a failure, `pickup(P)` could end in a state from which `drop(P)` cannot be done.
- Only legal actions apply. Every step costs 0.1.

An optimal rule: go to the target if the fuel covers the drive to it and from there to the station,
else go to the station and refuel.

## Maps (8 of 36 cells are walls)

| set | size | maps | passengers | places | tank | longest plan | step limit |
|---|---|---|---|---|---|---|---|
| training | 4x4, 5x5, 6x6 | 6 each | 2 | 4 | 12 | | |
| validation | 8x8 | 8 | 2 | 4 | own per map | 80 | 300 |
| test | 10x10, 12x12 | 32 each | 2 | 4 | own per map | 98, 126 | 300 |
| test | 10x10 | 32 | 2 | 8 | own per map | 116 | 300 |
| test | 20x20 | 32 | 4 | 4 | own per map | 357 (388) | 900 |

A map's own tank is the smallest one with which every place can be served, plus 0 to 50% at random. The
longest plans are those of the 8 development maps per size ("new"); in brackets, of the 32 test maps
("fresh").

Plain Taxi gets the last two rows too: `ten8_h0-11` and `twenty_h0-11` in `taxi_new_maps`, 12 maps each.
A model holds 20 and 3 random choices of passengers instead of all, with the taxi on every cell.

## Shared facts

Distances cannot be compared in our feature language, so no method could relate the fuel to a distance.
Every method therefore gets one more fact, `enough(X, Y, Z)`: whether the fuel is at least the steps from
X to Y plus those from Y to Z. The method chooses the places. The LLM gets it as a function, D2L and GRL
as features over the sets of their distance features (up to size 8, as all others). The amounts of fuel
and of a full tank are visible to all.

## Checks without an LLM

Hand rules, "go to the target if ..., else to the station". Training: share of the states of pickup / drop
that are in unsafe abstract states with no shared optimal action. Tests: whole task within twice the plan's
steps, 96 starts, zero-shot, development maps.

| go to the target if | unsafe, training | 8x8 | 10x10 | 12x12 | 10x10, 8 places | 20x20, 4 passengers |
|---|---|---|---|---|---|---|
| always (distance only) | .21 / .26 | .28 | .01 | .00 | .02 | .00 |
| fuel >= 5 | .12 / .14 | .36 | .08 | .02 | .06 | .00 |
| more than half a tank | .08 / .09 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| the fuel covers the drive to the target | .15 / .18 | .00 | .00 | .00 | .00 | .00 |
| ... and from there to the station (`enough`) | 0 / 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

So a safe abstraction with 5 abstract states exists for each operator, and a number learned with the
training tank does not transfer. "Half a tank" also finishes every task: it is not optimal (about 20%
more steps in the first check with one passenger), so success alone does not separate it from `enough`.

## To run

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 WITH=taxifuel   # without WITH the studies leave it out
    python -m reprel.rddl.grid_sampled taxifuel pickup     # seconds, also for drop
    python -m reprel.rddl.same_prompt run results/studies/same_facts/proposals_v2 \
      --ops taxifuel/pickup taxifuel/drop --versions through --most 30   # 30 LLM calls: ask Nick first
    python -m reprel.rddl.same_run d2l taxifuel pickup through           # also for drop
    python -m reprel.rddl.taxi_new_maps hard 4             # plain Taxi's models, with the new sizes

## Rounds 4 to 6 for drop with loops as the feedback (January 1, written before the calls)

With the rule of `../main/PLAN.md` no drop candidate of the corrected prompt passes in any of the five
runs, so Ours is 0. In the other domains such a run is asked again with its loops and failures as the
feedback (`../both_distances/both.py again`). The same is done here, with the same prompt code
(`same_no_loops.prompt`, unchanged): five runs, rounds 4 to 6, from the corrected prompt's rounds 1 to 3.
A run stops at the first round with a candidate that has no loop or failure from the training states in
which a plan begins drop. At most 15 Haiku calls, unusable answers included. Nothing is asked for pickup:
it passes in all five runs. Picks and tests as before (`pick_no_loops.py`, `test_no_loops.py`); a run
that still has no candidate counts as 0. Before it, rounds 4 to 6 were run with the old prompt and optimal
actions as the feedback; that row stays separate.
Code: `no_loop_rounds.py`, `run_no_loop_rounds.sh`. Answers: `no_loop_rounds/`.

Changed before any call (January 1, 16:52 UTC): the example now also shows the state that misleads the
agent, as in the no-loops feedback with "around" (7094e30b, Nick's yes at 16:49 UTC). `LOOP_CAUSE=1` turns
it on here, because Taxi's maps have only walls and its version is named "through". The prompt of round 4
was built without calls for all five runs: it has this state in runs 0 to 3 and not in run 4.
