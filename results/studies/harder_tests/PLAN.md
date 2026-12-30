# Office with blocking plants, and larger test maps for Office and Taxi

Asked for by Nick on Dec 30. Taxi has two more test sizes since: see `../taxi_fuel/PLAN.md`. The maps below were fixed before any method was scored on them.

## Office

- A move onto a plant is prevented. The agent stays where it is and gets -1.0 on top of the step's
  -0.1 (the original's ratio, -10 to -1). Until now the agent walked over plants and paid nothing.
- Maps are drawn by the rules of the original 12 x 9 map (`reprel/rddl/office_maps.py`): rooms of
  3 x 3 cells, a door in the middle of a wall, every room reachable, a plant in the middle of half of
  the rooms. Until now training and tests used the same map with other item places.
- Distances: "through" ignores plants, "around" goes around them. Walls are never crossed.

| set | size | maps | items | longest plan |
|---|---|---|---|---|
| training | 6x6, 9x6 | 6 + 6 | 3 | |
| validation | 12x9 | 4 | 3 | |
| test | 15x12, 18x15, 21x18 | 32 each, 3 starts | 6 | 221, 268, 286 |

The step limit of the whole task is 600 (elsewhere 300), at least twice the longest plan.

## Taxi

The rules are unchanged. Test maps: 8x8, 10x10 and 12x12, 12 each, two passengers, the same share of
wall cells as before (8 of 36). Longest plans 82, 92 and 121 steps; step limit 300 (was 200).

Distances in Taxi never cross walls, so on every map an action that lowers the distance to the target
is optimal. Size alone therefore does not make Taxi hard for a rule that uses this distance.

## To run again

Old results of Office (data, candidates, picks, scores) belong to the old rules. The sampled data,
the refined abstraction and the validation starts here are new. `learned_q/data` is not in git:

    export GRID_SAMPLED=1 PYTHONHASHSEED=0
    python -m reprel.rddl.grid_sampled office pickup     # about 1 minute, also for deliver
    python -m reprel.rddl.taxi_new_maps hard 4           # Taxi's solved models
