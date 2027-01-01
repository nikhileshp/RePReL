# The LLM's picked abstractions in first-order logic

The picks of `studies/refine_prune` (prompt with the refined abstraction, the rule so far, five runs per operator): 80 abstractions of 16 operators. Blocksworld, Hanoi and Logistics are not included.

- **Match:** 80 of 80 abstractions group states, actions and pairs exactly as the LLM's code does, in both directions, on the training states and on larger test maps.
- **Compared:** 746,190 states and 2,822,425 actions in training, 783,505 and 4,182,895 on larger maps, summed over the abstractions (at most 20,000 states per operator and map set; on larger maps of the grid domains, states met on random walks). No Q-value of a test map is used. This is a test on these states, not a proof for all states.
- **Distances:** 55 abstractions use at least one feature that states a distance, 25 use none. Of these 25, 17 also never look at a second cell.
- **Safe on the training data:** 2 of the 25 without a distance, 13 of the 55 with one.

## What is not plain first-order logic

- **The simulator's list order.** office/pickup/run0 (Wall Run), office/pickup/run1 (Compass and Walls), office/pickup/run2 (Second Wall), office/pickup/run3 (Neighbour Exits). Coffee can be on two cells. These features take the closest one, and on a tie the first in the list, or simply the first in the list. The relation `listed` stands for that order.
- **Comparisons of two distances** (`longer`, `closer`, `lessFar`) hold for maps of any size only with addition on row and column numbers.
- **Sums of damage** in Dungeon World (`Σ`) need numbers. The values are small and capped, but hit points are compared with a sum.
- **One laser, one bomb supply, one gold.** The Gold Miner code takes the first object of a kind. The formulas use the names Laser, Bomb and Gold for it.

## Reading the formulas

A feature is a finite family of formulas; its value says which of them hold. An abstract state is the vector of the state features, an abstract action the action's name with the vector of the action features. T is the feature's target. Directions: N, S, W, E. `states` says **distance** if a formula states a gap of two or more, a number of steps or a comparison of distances, and **second cell** if it does not, but looks two cells ahead.

| symbol | meaning |
|---|---|
| `at(T, l)` | T is on cell l |
| `here` | the agent's cell |
| `next(l, d)` | the cell next to l in direction d |
| `go(k, d)` | the cell k steps from the agent in direction d |
| `beyond(l, d, m)` | cell m lies further in direction d than l: the order of rows or columns |
| `within(l, k, m)` | m is at most k steps from l, ignoring walls |
| `longer(d, l)` | l is further away along d's axis than along the other axis |
| `closer(m, l), lessFar(a, b, c, e)` | comparisons of two distances |
| `right(d), left(d), back(d)` | d after a turn |
| `to, arg, way` | the action's cell, object and turn direction |
| `act(x)` | the action's name is x |
| `hp(o), dmg(o)` | hit points; damage of one strike (skeleton 1, dragon 2, wraith 3) |
| `∃≥k x (F)` | F holds for at least k values of x |
| `Σx: F (t)` | the sum of t over all x with F |
| `listed(m, l)` | m comes before l in the simulator's list: not a property of the state |

Everything else (holding, locked, open, soft, facing, ...) is a fact of the domain, with `open(l)`: the agent can enter l. `next` and `beyond` come from the cells' row and column numbers, which the features' code reads.

| auxiliary predicate | formula |
|---|---|
| `toward(d, T)` | ∃l (at(T, l) ∧ beyond(here, d, l)) |
| `gap2(d, T)` | ∃l (at(T, l) ∧ beyond(go(1, d), d, l)) |
| `gap3(d, T)` | ∃l (at(T, l) ∧ beyond(go(2, d), d, l)) |
| `gap4(d, T)` | ∃l (at(T, l) ∧ beyond(go(3, d), d, l)) |
| `aligned(T)` | ∃l (at(T, l) ∧ (¬∃d (vertical(d) ∧ beyond(here, d, l)) ∨ ¬∃d (horizontal(d) ∧ beyond(here, d, l)))) |
| `near5x5(l)` | ¬∃e (beyond(go(2, e), e, l)) |
| `along(d)` | way = d ∨ to = next(here, d) |
| `approach(T)` | ∃d (to = next(here, d) ∧ toward(d, T)) |
| `recede(T)` | ∃l (at(T, l)) ∧ ∃d (to = next(here, d) ∧ ¬toward(d, T)) |
| `gemAt(l)` | ∃o (at(o, l) ∧ key(o) ∧ gem(o)) |
| `keyAt(l)` | ∃o (at(o, l) ∧ key(o) ∧ ¬gem(o) ∧ ¬locked(o)) |
| `lockedKeyAt(l)` | ∃o (at(o, l) ∧ key(o) ∧ ¬gem(o) ∧ locked(o)) |
| `fits(T)` | ∃q (own(q) ∧ sameColour(q, T)) |
| `lockFits(l)` | ∃o (at(o, l) ∧ lock(o) ∧ fits(o)) |
| `lockShut(l)` | ∃o (at(o, l) ∧ lock(o) ∧ ¬fits(o)) |
| `bumps(l)` | lockedKeyAt(l) ∨ lockShut(l) |
| `clear(l)` | inside(l) ∧ ¬∃o (at(o, l) ∧ (key(o) ∨ lock(o))) |
| `passable(l, T)` | clear(l) ∨ at(T, l) ∧ fits(T) |
| `rocky(l)` | soft(l) ∨ hard(l) |
| `foe(o)` | enemy(o) ∧ ¬dead(o) |
| `beside(o)` | ∃l (at(o, l) ∧ within(here, 1, l) ∧ ¬(l = here)) |
| `standing(o)` | ¬(tree(o) ∧ used(o)) |
| `lead(d)` | at(porch, here) ∧ horizontal(d) ∧ toward(d, D) ∨ horizontal(d) ∧ toward(d, porch) ∨ vertical(d) ∧ toward(d, porch) ∧ ¬∃e (horizontal(e) ∧ toward(e, porch)) |
| `side(d)` | vertical(d) ∧ toward(d, porch) ∧ ∃e (horizontal(e) ∧ toward(e, porch)) |
| `awayV(T)` | ∃d (facing(d) ∧ vertical(d) ∧ toward(back(d), T)) |
| `major(d, T)` | toward(d, T) ∧ ∃l (at(T, l) ∧ (longer(d, l) ∨ vertical(d) ∧ ¬∃e (horizontal(e) ∧ longer(e, l)))) |
| `majorRow(d, T)` | toward(d, T) ∧ ∃l (at(T, l) ∧ (longer(d, l) ∨ horizontal(d) ∧ ¬∃e (vertical(e) ∧ longer(e, l)))) |
| `rowFirst(d, T)` | toward(d, T) ∧ (vertical(d) ∨ ¬∃e (vertical(e) ∧ toward(e, T))) |

| place | meaning | l is this place if |
|---|---|---|
| `porch` | the cell next to door D on the agent's side | ∃m (at(D, m) ∧ ∃e (horizontal(e) ∧ toward(e, D) ∧ l = next(m, back(e)))) |
| `waypoint` | the door while the agent is west of it, else the goal G | toward(E, door) ∧ at(door, l) ∨ ¬toward(E, door) ∧ at(G, l) |
| `aim` | the door while key K is held, else K | holding(K) ∧ at(door, l) ∨ ¬holding(K) ∧ at(K, l) |
| `nearest` | the cells of X closest to the agent (compares two distances) | at(X, l) ∧ ¬∃m (at(X, m) ∧ closer(m, l)) |
| `firstNearest` | among the closest cells of X, the first in the simulator's list | at(nearest, l) ∧ ¬∃m (at(nearest, m) ∧ listed(m, l)) |
| `firstListed` | the first cell of X in the simulator's list | at(X, l) ∧ ¬∃m (at(X, m) ∧ listed(m, l)) |
| `westNearest` | among the closest cells of X, the most western, then the most southern | at(nearest, l) ∧ ¬∃m (at(nearest, m) ∧ (beyond(m, E, l) ∨ ¬beyond(l, E, m) ∧ beyond(m, N, l))) |
| `goal` | the destination of passenger P | |
| `ring`, `eastPart` | the 8 cells around the agent; the window's cells to the east | |

## Taxi

| feature | meaning | formulas | states | picks |
|---|---|---|---|---|
| `OpenNeighbours` | which neighbour cells are open | D = N, S, W, E: open(go(1, D)) |  | 9 |
| `TargetToward(T)` | in which directions T lies | D = N, S, W, E: toward(D, T) |  | 5 |
| `TargetPlaced(T)` | T is on the map (not carried) | ∃l (at(T, l)) |  | 4 |
| `OffsetCap3(T)` | rows and columns to T, with direction, capped at 3 | D = N, S, W, E: toward(D, T)<br>D = N, S, W, E: gap2(D, T)<br>D = N, S, W, E: gap3(D, T) | distance | 3 |
| `DiagonalOpen(T)` | T is off both axes and the diagonal cell towards it is open | ∃d (vertical(d) ∧ toward(d, T) ∧ ∃e (horizontal(e) ∧ toward(e, T) ∧ open(next(go(1, d), e)))) |  | 2 |
| `OffsetCap2(T)` | rows and columns to T, with direction, capped at 2 | D = N, S, W, E: toward(D, T)<br>D = N, S, W, E: gap2(D, T) | distance | 2 |
| `SecondToward(T)` | T is at least 2 away on an axis, and the second cell is open | both axes: ∃d (vertical(d) ∧ gap2(d, T))<br>both axes: ∃d (vertical(d) ∧ gap2(d, T) ∧ open(go(2, d))) | distance | 2 |
| `DistanceCap3(T)` | steps to T ignoring walls, capped at 3 | ∃l (at(T, l) ∧ within(here, 0, l))<br>∃l (at(T, l) ∧ within(here, 1, l))<br>∃l (at(T, l) ∧ within(here, 2, l)) | distance | 1 |
| `KnightOpen(T)` | two cells along one axis and one along the other, towards T, is open | both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ (∃e (horizontal(e) ∧ toward(e, T) ∧ open(next(go(2, d), e))) ∨ ¬∃e (horizontal(e) ∧ toward(e, T)) ∧ open(go(2, d)))) | second cell | 1 |
| `LongerAxis(T)` | whether T is further away by rows, by columns or equally | both axes: ∃l (at(T, l) ∧ ∃d (vertical(d) ∧ longer(d, l))) | distance | 1 |
| `OpenSecond` | which cells two steps away are open | D = N, S, W, E: open(go(2, D)) | second cell | 1 |
| `OpenToward(T)` | the next cell towards T is open, per axis | both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ open(go(1, d))) |  | 1 |
| `TwoOpenToward(T)` | T is at least 2 away on an axis, and both next cells are open | both axes: ∃d (vertical(d) ∧ gap2(d, T))<br>both axes: ∃d (vertical(d) ∧ gap2(d, T) ∧ open(go(1, d)) ∧ open(go(2, d))) | distance | 1 |
| `Unavailable(P)` | P is in the taxi or delivered | holding(P) ∨ delivered(P) |  | 1 |
| `ActionDirection` (action) | direction of the action's cell, or of the turn | D = N, S, W, E: along(D) |  | 9 |
| `ActsOnTarget(T)` (action) | the action's object is T | arg = T |  | 8 |
| `MovesCloser(T)` (action) | the action's cell is one step closer to T | approach(T) |  | 2 |
| `PicksTarget(T)` (action) | the action picks up T | act(pickup) ∧ arg = T |  | 2 |
| `ActionAxis` (action) | whether the action's cell is in the row or the column | both axes: ∃d (vertical(d) ∧ to = next(here, d)) |  | 1 |

### taxi/pickup

| run | name | state features | action features | distance features | second cell | abstract states | unsafe |
|---|---|---|---|---|---|---|---|
| 0 | Clear Run | TargetPlaced(P), TargetToward(P), OpenNeighbours, TwoOpenToward(P) | ActionDirection, ActsOnTarget(P) | 1 | 0 | 144 | 0 |
| 1 | Near Offset | TargetPlaced(P), OffsetCap3(P), OpenNeighbours | ActionDirection, ActsOnTarget(P) | 1 | 0 | 130 | 0 |
| 2 | Status and Distance | Unavailable(P), TargetPlaced(P), DistanceCap3(P), TargetToward(P), OpenNeighbours | ActionDirection, PicksTarget(P), MovesCloser(P) | 1 | 0 | 100 | 2 |
| 3 | Productive Corner | TargetPlaced(P), TargetToward(P), OpenNeighbours, OpenSecond, DiagonalOpen(P) | ActionDirection, PicksTarget(P) | 0 | 1 | 174 | 0 |
| 4 | Close Offset | OffsetCap2(P), OpenNeighbours | ActionDirection, ActsOnTarget(P) | 1 | 0 | 126 | 0 |

Best of the five by the rule so far: run 3, **Productive Corner**.

- `TargetPlaced(P)`: ∃l (at(P, l))
- `TargetToward(P)`: D = N, S, W, E: toward(D, P)
- `OpenNeighbours`: D = N, S, W, E: open(go(1, D))
- `OpenSecond`: D = N, S, W, E: open(go(2, D))
- `DiagonalOpen(P)`: ∃d (vertical(d) ∧ toward(d, P) ∧ ∃e (horizontal(e) ∧ toward(e, P) ∧ open(next(go(1, d), e))))
- `ActionDirection`: D = N, S, W, E: along(D)
- `PicksTarget(P)`: act(pickup) ∧ arg = P

### taxi/drop

| run | name | state features | action features | distance features | second cell | abstract states | unsafe |
|---|---|---|---|---|---|---|---|
| 0 | Compass and Walls | TargetToward(goal), OpenNeighbours | ActionAxis, MovesCloser(goal), ActsOnTarget(P) | 0 | 0 | 78 | 3 |
| 1 | Close Offset | OffsetCap2(goal), OpenNeighbours | ActionDirection, ActsOnTarget(P) | 1 | 0 | 126 | 0 |
| 2 | Second Cell | OffsetCap3(goal), OpenNeighbours, SecondToward(goal) | ActionDirection, ActsOnTarget(P) | 2 | 0 | 148 | 0 |
| 3 | Longer Axis | TargetToward(goal), LongerAxis(goal), OpenNeighbours, SecondToward(goal) | ActionDirection, ActsOnTarget(P) | 2 | 0 | 146 | 0 |
| 4 | Knight View | OffsetCap3(goal), OpenToward(goal), DiagonalOpen(goal), KnightOpen(goal) | ActionDirection, ActsOnTarget(P) | 1 | 1 | 115 | 0 |

Best of the five by the rule so far: run 4, **Knight View**.

- `OffsetCap3(goal)`: D = N, S, W, E: toward(D, goal); D = N, S, W, E: gap2(D, goal); D = N, S, W, E: gap3(D, goal)
- `OpenToward(goal)`: both axes: ∃d (vertical(d) ∧ toward(d, goal) ∧ open(go(1, d)))
- `DiagonalOpen(goal)`: ∃d (vertical(d) ∧ toward(d, goal) ∧ ∃e (horizontal(e) ∧ toward(e, goal) ∧ open(next(go(1, d), e))))
- `KnightOpen(goal)`: both axes: ∃d (vertical(d) ∧ toward(d, goal) ∧ (∃e (horizontal(e) ∧ toward(e, goal) ∧ open(next(go(2, d), e))) ∨ ¬∃e (horizontal(e) ∧ toward(e, goal)) ∧ open(go(2, d))))
- `ActionDirection`: D = N, S, W, E: along(D)
- `ActsOnTarget(P)`: arg = P

## Box World

| feature | meaning | formulas | states | picks |
|---|---|---|---|---|
| `TargetToward(T)` | in which directions T lies | D = N, S, W, E: toward(D, T) |  | 7 |
| `LongerAxis(T)` | whether T is further away by rows, by columns or equally | both axes: ∃l (at(T, l) ∧ ∃d (vertical(d) ∧ longer(d, l))) | distance | 2 |
| `NothingOwned` | no key is owned | ¬∃o (own(o)) |  | 2 |
| `OffsetCap2(T)` | rows and columns to T, with direction, capped at 2 | D = N, S, W, E: toward(D, T)<br>D = N, S, W, E: gap2(D, T) | distance | 2 |
| `TargetPlaced(T)` | T is on the map (not carried) | ∃l (at(T, l)) |  | 2 |
| `BlockedCount4` | number of blocked cells in the 5x5 window, capped at 4 | ∃≥1 o (∃l (at(o, l) ∧ near5x5(l) ∧ (key(o) ∧ ¬gem(o) ∧ locked(o) ∨ lock(o) ∧ ¬fits(o))))<br>∃≥2 o (∃l (at(o, l) ∧ near5x5(l) ∧ (key(o) ∧ ¬gem(o) ∧ locked(o) ∨ lock(o) ∧ ¬fits(o))))<br>∃≥3 o (∃l (at(o, l) ∧ near5x5(l) ∧ (key(o) ∧ ¬gem(o) ∧ locked(o) ∨ lock(o) ∧ ¬fits(o))))<br>∃≥4 o (∃l (at(o, l) ∧ near5x5(l) ∧ (key(o) ∧ ¬gem(o) ∧ locked(o) ∨ lock(o) ∧ ¬fits(o)))) | second cell | 1 |
| `KeyFits(L)` | the owned key opens L | fits(L) |  | 1 |
| `KeyStatus(K)` | K is owned, locked or free | own(K)<br>locked(K) |  | 1 |
| `NeighbourContents` | what is on each neighbour cell | D = N, S, W, E: inside(go(1, D))<br>D = N, S, W, E: gemAt(go(1, D))<br>D = N, S, W, E: keyAt(go(1, D))<br>D = N, S, W, E: lockedKeyAt(go(1, D))<br>D = N, S, W, E: lockFits(go(1, D))<br>D = N, S, W, E: lockShut(go(1, D)) |  | 1 |
| `NeighbourHazards` | each neighbour cell: outside, blocked, wrong key or gem, other | D = N, S, W, E: inside(go(1, D))<br>D = N, S, W, E: bumps(go(1, D))<br>D = N, S, W, E: ¬bumps(go(1, D)) ∧ (gemAt(go(1, D)) ∨ ∃o (at(o, go(1, D)) ∧ key(o) ∧ ¬∃q (own(q) ∧ sameColour(q, o)))) |  | 1 |
| `NeighbourKinds(T)` | each neighbour cell: T, blocked, a key or other | D = N, S, W, E: at(T, go(1, D))<br>D = N, S, W, E: ¬at(T, go(1, D)) ∧ keyAt(go(1, D))<br>D = N, S, W, E: ¬at(T, go(1, D)) ∧ inside(go(1, D)) ∧ ¬bumps(go(1, D)) |  | 1 |
| `ObstacleMap` | the 8 surrounding and 4 second cells: blocked, empty, fitting lock, key | D = N, S, W, E: clear(go(1, D))<br>D = N, S, W, E: lockFits(go(1, D))<br>D = N, S, W, E: keyAt(go(1, D)) ∨ gemAt(go(1, D))<br>clear(next(go(1, N), W))<br>lockFits(next(go(1, N), W))<br>keyAt(next(go(1, N), W)) ∨ gemAt(next(go(1, N), W))<br>clear(next(go(1, N), E))<br>lockFits(next(go(1, N), E))<br>keyAt(next(go(1, N), E)) ∨ gemAt(next(go(1, N), E))<br>clear(next(go(1, S), W))<br>lockFits(next(go(1, S), W))<br>keyAt(next(go(1, S), W)) ∨ gemAt(next(go(1, S), W))<br>clear(next(go(1, S), E))<br>lockFits(next(go(1, S), E))<br>keyAt(next(go(1, S), E)) ∨ gemAt(next(go(1, S), E))<br>D = N, S, W, E: clear(go(2, D))<br>D = N, S, W, E: lockFits(go(2, D))<br>D = N, S, W, E: keyAt(go(2, D)) ∨ gemAt(go(2, D)) | second cell | 1 |
| `PassableNeighbours(T)` | which neighbour cells are empty or T with its key owned | D = N, S, W, E: passable(go(1, D), T) |  | 1 |
| `PassableToward(T)` | which of them bring the agent closer to T | D = N, S, W, E: toward(D, T) ∧ passable(go(1, D), T) |  | 1 |
| `RingClasses(T)` | the 8 surrounding cells: T, outside, blocked or passable | D = N, S, W, E: at(T, go(1, D))<br>D = N, S, W, E: ¬at(T, go(1, D)) ∧ inside(go(1, D))<br>D = N, S, W, E: ¬at(T, go(1, D)) ∧ bumps(go(1, D))<br>at(T, next(go(1, N), W))<br>¬at(T, next(go(1, N), W)) ∧ inside(next(go(1, N), W))<br>¬at(T, next(go(1, N), W)) ∧ bumps(next(go(1, N), W))<br>at(T, next(go(1, N), E))<br>¬at(T, next(go(1, N), E)) ∧ inside(next(go(1, N), E))<br>¬at(T, next(go(1, N), E)) ∧ bumps(next(go(1, N), E))<br>at(T, next(go(1, S), W))<br>¬at(T, next(go(1, S), W)) ∧ inside(next(go(1, S), W))<br>¬at(T, next(go(1, S), W)) ∧ bumps(next(go(1, S), W))<br>at(T, next(go(1, S), E))<br>¬at(T, next(go(1, S), E)) ∧ inside(next(go(1, S), E))<br>¬at(T, next(go(1, S), E)) ∧ bumps(next(go(1, S), E)) |  | 1 |
| `SecondClass(T)` | the second cell along the longer axis to T: T, blocked, empty, ... | ∃d (major(d, T) ∧ at(T, go(2, d)))<br>∃d (major(d, T) ∧ ¬at(T, go(2, d)) ∧ clear(go(2, d)))<br>∃d (major(d, T) ∧ ¬at(T, go(2, d)) ∧ lockFits(go(2, d)))<br>∃d (major(d, T) ∧ ¬at(T, go(2, d)) ∧ (keyAt(go(2, d)) ∨ gemAt(go(2, d)))) | distance | 1 |
| `StepClasses(T)` | the next cell towards T, per axis: T, blocked, empty, lock, key | both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ at(T, go(1, d)))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ ¬at(T, go(1, d)) ∧ clear(go(1, d)))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ ¬at(T, go(1, d)) ∧ lockFits(go(1, d)))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ ¬at(T, go(1, d)) ∧ (keyAt(go(1, d)) ∨ gemAt(go(1, d)))) |  | 1 |
| `StepContents(T)` | what is on the next cell towards T, per axis | both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ inside(go(1, d)))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ gemAt(go(1, d)))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ keyAt(go(1, d)))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ lockedKeyAt(go(1, d)))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ lockFits(go(1, d)))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ lockShut(go(1, d))) |  | 1 |
| `StepKinds(T)` | the next cell towards T, per axis: T, blocked, empty or other | both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ at(T, go(1, d)))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ ¬at(T, go(1, d)) ∧ clear(go(1, d)))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ ¬at(T, go(1, d)) ∧ inside(go(1, d)) ∧ ¬bumps(go(1, d))) |  | 1 |
| `WindowContents` | what is on each cell of the 5x5 window | inside(here)<br>gemAt(here)<br>keyAt(here)<br>lockedKeyAt(here)<br>lockFits(here)<br>lockShut(here)<br>D = N, S, W, E: inside(go(1, D))<br>D = N, S, W, E: gemAt(go(1, D))<br>D = N, S, W, E: keyAt(go(1, D))<br>D = N, S, W, E: lockedKeyAt(go(1, D))<br>D = N, S, W, E: lockFits(go(1, D))<br>D = N, S, W, E: lockShut(go(1, D))<br>D = N, S, W, E: inside(go(2, D))<br>D = N, S, W, E: gemAt(go(2, D))<br>D = N, S, W, E: keyAt(go(2, D))<br>D = N, S, W, E: lockedKeyAt(go(2, D))<br>D = N, S, W, E: lockFits(go(2, D))<br>D = N, S, W, E: lockShut(go(2, D))<br>inside(next(go(1, N), W))<br>gemAt(next(go(1, N), W))<br>keyAt(next(go(1, N), W))<br>lockedKeyAt(next(go(1, N), W))<br>lockFits(next(go(1, N), W))<br>lockShut(next(go(1, N), W))<br>inside(next(go(1, N), E))<br>gemAt(next(go(1, N), E))<br>keyAt(next(go(1, N), E))<br>lockedKeyAt(next(go(1, N), E))<br>lockFits(next(go(1, N), E))<br>lockShut(next(go(1, N), E))<br>inside(next(go(1, S), W))<br>gemAt(next(go(1, S), W))<br>keyAt(next(go(1, S), W))<br>lockedKeyAt(next(go(1, S), W))<br>lockFits(next(go(1, S), W))<br>lockShut(next(go(1, S), W))<br>inside(next(go(1, S), E))<br>gemAt(next(go(1, S), E))<br>keyAt(next(go(1, S), E))<br>lockedKeyAt(next(go(1, S), E))<br>lockFits(next(go(1, S), E))<br>lockShut(next(go(1, S), E))<br>inside(next(go(2, N), W))<br>gemAt(next(go(2, N), W))<br>keyAt(next(go(2, N), W))<br>lockedKeyAt(next(go(2, N), W))<br>lockFits(next(go(2, N), W))<br>lockShut(next(go(2, N), W))<br>inside(next(go(2, N), E))<br>gemAt(next(go(2, N), E))<br>keyAt(next(go(2, N), E))<br>lockedKeyAt(next(go(2, N), E))<br>lockFits(next(go(2, N), E))<br>lockShut(next(go(2, N), E))<br>inside(next(go(2, S), W))<br>gemAt(next(go(2, S), W))<br>keyAt(next(go(2, S), W))<br>lockedKeyAt(next(go(2, S), W))<br>lockFits(next(go(2, S), W))<br>lockShut(next(go(2, S), W))<br>inside(next(go(2, S), E))<br>gemAt(next(go(2, S), E))<br>keyAt(next(go(2, S), E))<br>lockedKeyAt(next(go(2, S), E))<br>lockFits(next(go(2, S), E))<br>lockShut(next(go(2, S), E))<br>inside(next(go(2, W), N))<br>gemAt(next(go(2, W), N))<br>keyAt(next(go(2, W), N))<br>lockedKeyAt(next(go(2, W), N))<br>lockFits(next(go(2, W), N))<br>lockShut(next(go(2, W), N))<br>inside(next(go(2, W), S))<br>gemAt(next(go(2, W), S))<br>keyAt(next(go(2, W), S))<br>lockedKeyAt(next(go(2, W), S))<br>lockFits(next(go(2, W), S))<br>lockShut(next(go(2, W), S))<br>inside(next(go(2, E), N))<br>gemAt(next(go(2, E), N))<br>keyAt(next(go(2, E), N))<br>lockedKeyAt(next(go(2, E), N))<br>lockFits(next(go(2, E), N))<br>lockShut(next(go(2, E), N))<br>inside(next(go(2, E), S))<br>gemAt(next(go(2, E), S))<br>keyAt(next(go(2, E), S))<br>lockedKeyAt(next(go(2, E), S))<br>lockFits(next(go(2, E), S))<br>lockShut(next(go(2, E), S))<br>inside(next(next(go(2, N), W), W))<br>gemAt(next(next(go(2, N), W), W))<br>keyAt(next(next(go(2, N), W), W))<br>lockedKeyAt(next(next(go(2, N), W), W))<br>lockFits(next(next(go(2, N), W), W))<br>lockShut(next(next(go(2, N), W), W))<br>inside(next(next(go(2, N), E), E))<br>gemAt(next(next(go(2, N), E), E))<br>keyAt(next(next(go(2, N), E), E))<br>lockedKeyAt(next(next(go(2, N), E), E))<br>lockFits(next(next(go(2, N), E), E))<br>lockShut(next(next(go(2, N), E), E))<br>inside(next(next(go(2, S), W), W))<br>gemAt(next(next(go(2, S), W), W))<br>keyAt(next(next(go(2, S), W), W))<br>lockedKeyAt(next(next(go(2, S), W), W))<br>lockFits(next(next(go(2, S), W), W))<br>lockShut(next(next(go(2, S), W), W))<br>inside(next(next(go(2, S), E), E))<br>gemAt(next(next(go(2, S), E), E))<br>keyAt(next(next(go(2, S), E), E))<br>lockedKeyAt(next(next(go(2, S), E), E))<br>lockFits(next(next(go(2, S), E), E))<br>lockShut(next(next(go(2, S), E), E)) | second cell | 1 |
| `ActionDirection` (action) | direction of the action's cell, or of the turn | D = N, S, W, E: along(D) |  | 10 |
| `EntersTarget(T)` (action) | the action's cell is T's | at(T, to) |  | 3 |
| `BumpsInto` (action) | the action's cell has a locked key or a lock that does not fit | bumps(to) |  | 2 |
| `MovesCloser(T)` (action) | the action's cell is one step closer to T | approach(T) |  | 2 |
| `EntersClass(T)` (action) | the action's cell: T, blocked, empty or other | at(T, to)<br>¬at(T, to) ∧ clear(to)<br>¬at(T, to) ∧ inside(to) ∧ ¬bumps(to) |  | 1 |

### boxworld/pick_key

| run | name | state features | action features | distance features | second cell | abstract states | unsafe |
|---|---|---|---|---|---|---|---|
| 0 | Neighbour Contents | TargetToward(K), NeighbourContents, NothingOwned | ActionDirection, EntersTarget(K) | 0 | 0 | 250 | 20 |
| 1 | Full Window | TargetPlaced(K), TargetToward(K), WindowContents | ActionDirection, EntersTarget(K) | 0 | 1 | 2165 | 11 |
| 2 | Obstacle Map | TargetToward(K), ObstacleMap | ActionDirection | 0 | 1 | 1147 | 15 |
| 3 | Ring and Count | KeyStatus(K), TargetToward(K), RingClasses(K), BlockedCount4 | ActionDirection, MovesCloser(K), BumpsInto | 0 | 1 | 690 | 19 |
| 4 | Major Axis | TargetPlaced(K), TargetToward(K), LongerAxis(K), StepClasses(K), SecondClass(K), NothingOwned | ActionDirection, MovesCloser(K), BumpsInto | 2 | 0 | 129 | 8 |

Best of the five by the rule so far: run 1, **Full Window**.

- `TargetPlaced(K)`: ∃l (at(K, l))
- `TargetToward(K)`: D = N, S, W, E: toward(D, K)
- `WindowContents`: inside(here); gemAt(here); keyAt(here); lockedKeyAt(here); lockFits(here); lockShut(here); D = N, S, W, E: inside(go(1, D)); D = N, S, W, E: gemAt(go(1, D)); D = N, S, W, E: keyAt(go(1, D)); D = N, S, W, E: lockedKeyAt(go(1, D)); D = N, S, W, E: lockFits(go(1, D)); D = N, S, W, E: lockShut(go(1, D)); D = N, S, W, E: inside(go(2, D)); D = N, S, W, E: gemAt(go(2, D)); D = N, S, W, E: keyAt(go(2, D)); D = N, S, W, E: lockedKeyAt(go(2, D)); D = N, S, W, E: lockFits(go(2, D)); D = N, S, W, E: lockShut(go(2, D)); inside(next(go(1, N), W)); gemAt(next(go(1, N), W)); keyAt(next(go(1, N), W)); lockedKeyAt(next(go(1, N), W)); lockFits(next(go(1, N), W)); lockShut(next(go(1, N), W)); inside(next(go(1, N), E)); gemAt(next(go(1, N), E)); keyAt(next(go(1, N), E)); lockedKeyAt(next(go(1, N), E)); lockFits(next(go(1, N), E)); lockShut(next(go(1, N), E)); inside(next(go(1, S), W)); gemAt(next(go(1, S), W)); keyAt(next(go(1, S), W)); lockedKeyAt(next(go(1, S), W)); lockFits(next(go(1, S), W)); lockShut(next(go(1, S), W)); inside(next(go(1, S), E)); gemAt(next(go(1, S), E)); keyAt(next(go(1, S), E)); lockedKeyAt(next(go(1, S), E)); lockFits(next(go(1, S), E)); lockShut(next(go(1, S), E)); inside(next(go(2, N), W)); gemAt(next(go(2, N), W)); keyAt(next(go(2, N), W)); lockedKeyAt(next(go(2, N), W)); lockFits(next(go(2, N), W)); lockShut(next(go(2, N), W)); inside(next(go(2, N), E)); gemAt(next(go(2, N), E)); keyAt(next(go(2, N), E)); lockedKeyAt(next(go(2, N), E)); lockFits(next(go(2, N), E)); lockShut(next(go(2, N), E)); inside(next(go(2, S), W)); gemAt(next(go(2, S), W)); keyAt(next(go(2, S), W)); lockedKeyAt(next(go(2, S), W)); lockFits(next(go(2, S), W)); lockShut(next(go(2, S), W)); inside(next(go(2, S), E)); gemAt(next(go(2, S), E)); keyAt(next(go(2, S), E)); lockedKeyAt(next(go(2, S), E)); lockFits(next(go(2, S), E)); lockShut(next(go(2, S), E)); inside(next(go(2, W), N)); gemAt(next(go(2, W), N)); keyAt(next(go(2, W), N)); lockedKeyAt(next(go(2, W), N)); lockFits(next(go(2, W), N)); lockShut(next(go(2, W), N)); inside(next(go(2, W), S)); gemAt(next(go(2, W), S)); keyAt(next(go(2, W), S)); lockedKeyAt(next(go(2, W), S)); lockFits(next(go(2, W), S)); lockShut(next(go(2, W), S)); inside(next(go(2, E), N)); gemAt(next(go(2, E), N)); keyAt(next(go(2, E), N)); lockedKeyAt(next(go(2, E), N)); lockFits(next(go(2, E), N)); lockShut(next(go(2, E), N)); inside(next(go(2, E), S)); gemAt(next(go(2, E), S)); keyAt(next(go(2, E), S)); lockedKeyAt(next(go(2, E), S)); lockFits(next(go(2, E), S)); lockShut(next(go(2, E), S)); inside(next(next(go(2, N), W), W)); gemAt(next(next(go(2, N), W), W)); keyAt(next(next(go(2, N), W), W)); lockedKeyAt(next(next(go(2, N), W), W)); lockFits(next(next(go(2, N), W), W)); lockShut(next(next(go(2, N), W), W)); inside(next(next(go(2, N), E), E)); gemAt(next(next(go(2, N), E), E)); keyAt(next(next(go(2, N), E), E)); lockedKeyAt(next(next(go(2, N), E), E)); lockFits(next(next(go(2, N), E), E)); lockShut(next(next(go(2, N), E), E)); inside(next(next(go(2, S), W), W)); gemAt(next(next(go(2, S), W), W)); keyAt(next(next(go(2, S), W), W)); lockedKeyAt(next(next(go(2, S), W), W)); lockFits(next(next(go(2, S), W), W)); lockShut(next(next(go(2, S), W), W)); inside(next(next(go(2, S), E), E)); gemAt(next(next(go(2, S), E), E)); keyAt(next(next(go(2, S), E), E)); lockedKeyAt(next(next(go(2, S), E), E)); lockFits(next(next(go(2, S), E), E)); lockShut(next(next(go(2, S), E), E))
- `ActionDirection`: D = N, S, W, E: along(D)
- `EntersTarget(K)`: at(K, to)

### boxworld/unlock

| run | name | state features | action features | distance features | second cell | abstract states | unsafe |
|---|---|---|---|---|---|---|---|
| 0 | Axis Contents | TargetToward(L), LongerAxis(L), StepContents(L) | ActionDirection | 1 | 0 | 33 | 0 |
| 1 | Passable Progress | PassableToward(L), PassableNeighbours(L) | ActionDirection | 0 | 0 | 49 | 1 |
| 2 | Step Kinds | TargetToward(L), StepKinds(L) | ActionDirection, EntersClass(L) | 0 | 0 | 23 | 1 |
| 3 | Neighbour Kinds | OffsetCap2(L), NeighbourKinds(L) | ActionDirection | 1 | 0 | 92 | 1 |
| 4 | Key Hazards | KeyFits(L), OffsetCap2(L), NeighbourHazards | ActionDirection, EntersTarget(L) | 1 | 0 | 109 | 0 |

Best of the five by the rule so far: run 4, **Key Hazards**.

- `KeyFits(L)`: fits(L)
- `OffsetCap2(L)`: D = N, S, W, E: toward(D, L); D = N, S, W, E: gap2(D, L)
- `NeighbourHazards`: D = N, S, W, E: inside(go(1, D)); D = N, S, W, E: bumps(go(1, D)); D = N, S, W, E: ¬bumps(go(1, D)) ∧ (gemAt(go(1, D)) ∨ ∃o (at(o, go(1, D)) ∧ key(o) ∧ ¬∃q (own(q) ∧ sameColour(q, o))))
- `ActionDirection`: D = N, S, W, E: along(D)
- `EntersTarget(L)`: at(L, to)

## MiniGrid

| feature | meaning | formulas | states | picks |
|---|---|---|---|---|
| `AheadKind(T)` | the cell ahead: wall, empty, T, door or other | wallAhead()<br>emptyAhead()<br>ahead(T)<br>ahead(door) |  | 7 |
| `Facing` | the agent's direction | D = N, S, W, E: facing(D) |  | 6 |
| `DoorOpen` | the door is open | doorOpen() |  | 5 |
| `OpenToward(T)` | the next cell towards T is open, per axis | both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ open(go(1, d))) |  | 5 |
| `TargetToward(T)` | in which directions T lies | D = N, S, W, E: toward(D, T) |  | 5 |
| `AheadIsTarget(T)` | T is on the cell ahead | ∃d (facing(d) ∧ at(T, go(1, d))) |  | 4 |
| `HandEmpty` | nothing is held | ¬∃o (holding(o)) |  | 4 |
| `HeldStatus(T)` | the hand holds nothing, T or something else | holding(T)<br>∃o (holding(o)) |  | 4 |
| `AgentSideOfDoor` | the agent is west of, east of or in the door's column | D = W, E: toward(D, door) |  | 3 |
| `DoorState` | the door is open, closed or locked | doorOpen()<br>doorLocked() |  | 3 |
| `FacingTarget(T)` | the agent faces towards T, away from it, or neither | ∃d (facing(d) ∧ toward(d, T))<br>∃d (facing(d) ∧ toward(back(d), T)) |  | 3 |
| `OffsetCap2(T)` | rows and columns to T, with direction, capped at 2 | D = N, S, W, E: toward(D, T)<br>D = N, S, W, E: gap2(D, T) | distance | 3 |
| `AgentWestOfDoor` | the agent is west of the door | D = E: toward(D, door) |  | 2 |
| `OffsetCap3(T)` | rows and columns to T, with direction, capped at 3 | D = N, S, W, E: toward(D, T)<br>D = N, S, W, E: gap2(D, T)<br>D = N, S, W, E: gap3(D, T) | distance | 2 |
| `OpenAhead` | the cell ahead can be entered | ∃d (facing(d) ∧ open(go(1, d))) |  | 2 |
| `OpenNeighbours` | which neighbour cells are open | D = N, S, W, E: open(go(1, D)) |  | 2 |
| `RowOffsetCap2(T)` | rows to T, with direction, capped at 2 | D = N, S: toward(D, T)<br>D = N, S: gap2(D, T) | distance | 2 |
| `TargetPlaced(T)` | T is on the map (not carried) | ∃l (at(T, l)) |  | 2 |
| `TargetSide(T)` | T is ahead, behind, to the right or left | ∃d (facing(d) ∧ toward(d, T))<br>∃d (facing(d) ∧ toward(right(d), T))<br>∃d (facing(d) ∧ toward(back(d), T))<br>∃d (facing(d) ∧ toward(left(d), T)) |  | 2 |
| `AheadEmpty` | the cell ahead is empty | emptyAhead() |  | 1 |
| `AheadPlain` | the cell ahead: wall, empty or something | wallAhead()<br>emptyAhead() |  | 1 |
| `ColumnFirstOpen(T)` | the next cell towards T is open, along the row if possible | ∃d (horizontal(d) ∧ toward(d, T) ∧ open(go(1, d))) ∨ ¬∃d (horizontal(d) ∧ toward(d, T)) ∧ ∃d (vertical(d) ∧ toward(d, T) ∧ open(go(1, d))) |  | 1 |
| `ColumnGapCap3(T)` | columns to T without direction, capped at 3 | ∃d (horizontal(d) ∧ toward(d, T))<br>∃d (horizontal(d) ∧ gap2(d, T))<br>∃d (horizontal(d) ∧ gap3(d, T)) | distance | 1 |
| `CornerOpen(T)` | the next cell towards T is open, diagonal unless T is aligned | ∃d (vertical(d) ∧ toward(d, T) ∧ ∃e (horizontal(e) ∧ toward(e, T) ∧ open(next(go(1, d), e)))) ∨ aligned(T) ∧ ∃d (toward(d, T) ∧ open(go(1, d))) |  | 1 |
| `EastGapCap3(T)` | T is at least 2, at least 3 columns to the east | D = E: gap2(D, T)<br>D = E: gap3(D, T) | distance | 1 |
| `FacingAxis(T)` | as FacingTarget, for rows and columns separately | both axes: ∃d (facing(d) ∧ vertical(d) ∧ toward(d, T))<br>both axes: ∃d (facing(d) ∧ vertical(d) ∧ toward(back(d), T)) |  | 1 |
| `FacingRow` | the agent faces along its row | ∃d (facing(d) ∧ horizontal(d)) |  | 1 |
| `FacingSideways(T)` | facing towards T, or at a right angle to a direction towards T | ∃d (facing(d) ∧ toward(d, T))<br>∃d (facing(d) ∧ ¬toward(d, T) ∧ (toward(right(d), T) ∨ toward(left(d), T))) |  | 1 |
| `HeadingClass(T)` | facing along or across the row, towards T or away | both axes: ∃d (facing(d) ∧ vertical(d) ∧ toward(d, T))<br>awayV(T)<br>∃d (facing(d) ∧ vertical(d)) |  | 1 |
| `KeyBetween(T)` | another key lies in the rectangle between the agent and T | ∃l (at(T, l) ∧ ∃o (key(o) ∧ ¬(o = T) ∧ ∃m (at(o, m) ∧ ¬∃d (beyond(here, d, m) ∧ beyond(l, d, m))))) |  | 1 |
| `KeyFitsDoor(T)` | T has the door's colour | sameColour(T, door) |  | 1 |
| `OffsetCap4(T)` | rows and columns to T, with direction, capped at 4 | D = N, S, W, E: toward(D, T)<br>D = N, S, W, E: gap2(D, T)<br>D = N, S, W, E: gap3(D, T)<br>D = N, S, W, E: gap4(D, T) | distance | 1 |
| `OffsetGap(T)` | T is at least 2 rows, at least 2 columns away | both axes: ∃d (vertical(d) ∧ gap2(d, T)) | distance | 1 |
| `OpenAcross(T)` | the two cells beside the agent, the one towards T first | D = S: ∃d (facing(d) ∧ horizontal(d)) ∧ ∃e (vertical(e) ∧ (toward(e, T) ∨ e = D ∧ ¬∃d (vertical(d) ∧ toward(d, T))) ∧ open(go(1, e)))<br>D = S: ∃d (facing(d) ∧ horizontal(d)) ∧ ∃e (vertical(e) ∧ (toward(e, T) ∨ e = D ∧ ¬∃d (vertical(d) ∧ toward(d, T))) ∧ open(go(1, back(e))))<br>∃d (facing(d) ∧ vertical(d)) ∧ ∃e (horizontal(e) ∧ toward(e, T) ∧ open(go(1, e)))<br>∃d (facing(d) ∧ vertical(d)) ∧ ∃e (horizontal(e) ∧ toward(e, T) ∧ open(go(1, back(e)))) |  | 1 |
| `OpenBeside` | the cells left and right of the agent can be entered | ∃d (facing(d) ∧ open(go(1, left(d))))<br>∃d (facing(d) ∧ open(go(1, right(d)))) |  | 1 |
| `RouteOpen` | the next cells on the way to the front of the door are open | ∃d (lead(d) ∧ open(go(1, d)))<br>∃d (side(d) ∧ open(go(1, d))) |  | 1 |
| `RouteTurn` | the direction to take to the front of the door, seen from the agent | ∃d (facing(d) ∧ lead(d))<br>∃d (facing(d) ∧ lead(right(d)))<br>∃d (facing(d) ∧ lead(back(d))) |  | 1 |
| `SameSideOfDoor(T)` | T and the agent are on the same side of the door | ∃l (at(T, l) ∧ ∃m (at(door, m) ∧ ¬∃d (horizontal(d) ∧ (beyond(l, d, m) ∧ ¬beyond(here, d, m) ∨ ¬beyond(l, d, m) ∧ beyond(here, d, m))))) |  | 1 |
| `SecondToward(T)` | T is at least 2 away on an axis, and the second cell is open | both axes: ∃d (vertical(d) ∧ gap2(d, T))<br>both axes: ∃d (vertical(d) ∧ gap2(d, T) ∧ open(go(2, d))) | distance | 1 |
| `SideOfDoor(T)` | T is west of, east of or in the door's column | D = W, E: ∃l (at(T, l) ∧ ∃m (at(door, m) ∧ beyond(l, D, m))) |  | 1 |
| `SquareDistanceCap3(T)` | the larger of row and column gap to T, capped at 3 | ∃d (toward(d, T))<br>∃d (gap2(d, T))<br>∃d (gap3(d, T)) | distance | 1 |
| `TargetHere(T)` | T is on the agent's cell | at(T, here) |  | 1 |
| `TurnsToward(T)` (action) | the agent turns or steps in a direction towards T | ∃d (along(d) ∧ toward(d, T)) |  | 8 |
| `ActionDirection` (action) | direction of the action's cell, or of the turn | D = N, S, W, E: along(D) |  | 5 |
| `ActionObject(T)` (action) | the action's object: T, the door or other | arg = T<br>arg = door |  | 3 |
| `ActsOnTarget(T)` (action) | the action's object is T | arg = T |  | 2 |
| `LeavesTarget(T)` (action) | the agent turns away from T, or its step leads further from T | act(turn) ∧ toward(back(way), T) ∨ recede(T) |  | 2 |
| `MovesCloser(T)` (action) | the action's cell is one step closer to T | approach(T) |  | 2 |
| `TurnsAway(T)` (action) | the agent turns or steps in a direction away from T | ∃d (along(d) ∧ toward(back(d), T)) |  | 2 |
| `ActionMoveDirection` (action) | direction of the action's cell (nothing for a turn) | D = N, S, W, E: to = next(here, D) |  | 1 |
| `ActionSide` (action) | direction of the action seen from the agent: ahead, right, back or left | ∃d (facing(d) ∧ along(d))<br>∃d (facing(d) ∧ along(right(d)))<br>∃d (facing(d) ∧ along(back(d)))<br>∃d (facing(d) ∧ along(left(d))) |  | 1 |
| `DoorManoeuvre(T)` (action) | step towards T; turn along T's row or column, towards T or not | act(move) ∧ approach(T)<br>act(turn) ∧ horizontal(way) ∧ awayV(T)<br>act(turn) ∧ horizontal(way) ∧ ¬awayV(T) ∧ toward(way, T)<br>act(turn) ∧ vertical(way)<br>act(turn) ∧ vertical(way) ∧ toward(way, T)<br>act(turn) ∧ vertical(way) ∧ ¬∃d (vertical(d) ∧ toward(d, T)) ∧ open(go(1, way))<br>act(turn) ∧ vertical(way) ∧ ∃d (vertical(d) ∧ toward(d, T)) |  | 1 |
| `EntersAdjacent(T)` (action) | the action's cell is next to T | act(move) ∧ ∃l (at(T, l) ∧ within(to, 1, l) ∧ ¬(l = to)) | second cell | 1 |
| `EntersTarget(T)` (action) | the action's cell is T's | at(T, to) |  | 1 |
| `RouteStep` (action) | along the way to the front of the door: first, second, back or other | ∃d (along(d) ∧ lead(d))<br>∃d (along(d) ∧ side(d) ∧ ¬lead(d))<br>∃d (along(d) ∧ lead(back(d)) ∧ ¬side(d))<br>∃d (along(d)) |  | 1 |
| `TogglesTarget(T)` (action) | the action opens T | act(toggle) ∧ arg = T |  | 1 |
| `TurnPreference(T)` (action) | turn towards T, along rows or columns; east or south if aligned | act(turn) ∧ vertical(way)<br>both axes: act(turn) ∧ vertical(way) ∧ (toward(way, T) ∨ ¬∃d (vertical(d) ∧ toward(d, T)) ∧ (way = E ∨ way = S)) |  | 1 |
| `TurnSide` (action) | the turn is to the right or to the left | ∃d (facing(d) ∧ way = right(d))<br>∃d (facing(d) ∧ way = left(d)) |  | 1 |
| `UsesDoor` (action) | the action's object is the door | arg = door |  | 1 |

### minigrid/pickup

| run | name | state features | action features | distance features | second cell | abstract states | unsafe |
|---|---|---|---|---|---|---|---|
| 0 | Same Side | HeldStatus(X), TargetPlaced(X), OffsetCap3(X), SameSideOfDoor(X), DoorState, KeyFitsDoor(X), AheadKind(X), Facing | ActionDirection, ActionObject(X), MovesCloser(X) | 1 | 0 | 248 | 10 |
| 1 | Agent's View | TargetSide(X), AheadKind(X), HeldStatus(X) | TurnSide, MovesCloser(X), ActionObject(X) | 0 | 0 | 26 | 6 |
| 2 | Facing the Key | HandEmpty, TargetToward(X), AheadIsTarget(X), FacingTarget(X), ColumnFirstOpen(X) | TurnsToward(X), ActsOnTarget(X) | 0 | 0 | 41 | 19 |
| 3 | Key in Between | HeldStatus(X), TargetPlaced(X), TargetToward(X), SquareDistanceCap3(X), KeyBetween(X), FacingTarget(X), DoorState, AheadKind(X) | TurnsToward(X), LeavesTarget(X), ActsOnTarget(X) | 1 | 0 | 163 | 14 |
| 4 | Side of the Door | HeldStatus(X), Facing, OffsetCap2(X), AheadKind(X), AgentSideOfDoor, SideOfDoor(X), OpenToward(X) | TurnsToward(X), EntersTarget(door), ActionObject(X) | 1 | 0 | 228 | 17 |

Best of the five by the rule so far: run 0, **Same Side**.

- `HeldStatus(X)`: holding(X); ∃o (holding(o))
- `TargetPlaced(X)`: ∃l (at(X, l))
- `OffsetCap3(X)`: D = N, S, W, E: toward(D, X); D = N, S, W, E: gap2(D, X); D = N, S, W, E: gap3(D, X)
- `SameSideOfDoor(X)`: ∃l (at(X, l) ∧ ∃m (at(door, m) ∧ ¬∃d (horizontal(d) ∧ (beyond(l, d, m) ∧ ¬beyond(here, d, m) ∨ ¬beyond(l, d, m) ∧ beyond(here, d, m)))))
- `DoorState`: doorOpen(); doorLocked()
- `KeyFitsDoor(X)`: sameColour(X, door)
- `AheadKind(X)`: wallAhead(); emptyAhead(); ahead(X); ahead(door)
- `Facing`: D = N, S, W, E: facing(D)
- `ActionDirection`: D = N, S, W, E: along(D)
- `ActionObject(X)`: arg = X; arg = door
- `MovesCloser(X)`: approach(X)

### minigrid/unlock

| run | name | state features | action features | distance features | second cell | abstract states | unsafe |
|---|---|---|---|---|---|---|---|
| 0 | Route to the Door | AheadIsTarget(D), OffsetCap2(porch), RouteTurn, RouteOpen | RouteStep | 1 | 0 | 120 | 10 |
| 1 | Offset and Heading | AheadIsTarget(D), OffsetCap3(D), FacingAxis(D), OpenNeighbours | TurnsToward(D), LeavesTarget(D), EntersAdjacent(D) | 1 | 1 | 418 | 5 |
| 2 | Door Manoeuvre | ColumnGapCap3(D), RowOffsetCap2(D), HeadingClass(D), OpenAhead, OpenAcross(D) | DoorManoeuvre(D) | 2 | 0 | 236 | 27 |
| 3 | Corner View | EastGapCap3(D), RowOffsetCap2(D), Facing, AheadIsTarget(D), AheadEmpty, CornerOpen(D) | ActionDirection, TurnsToward(D), TogglesTarget(D) | 2 | 0 | 128 | 3 |
| 4 | Relative Route | FacingRow, TargetSide(D), TargetSide(porch), OffsetGap(porch), AheadKind(D), OpenToward(porch), SecondToward(porch) | ActionSide | 2 | 0 | 202 | 4 |

Best of the five by the rule so far: run 4, **Relative Route**.

- `FacingRow`: ∃d (facing(d) ∧ horizontal(d))
- `TargetSide(D)`: D = : ∃d (facing(d) ∧ toward(d, D)); D = : ∃d (facing(d) ∧ toward(right(d), D)); D = : ∃d (facing(d) ∧ toward(back(d), D)); D = : ∃d (facing(d) ∧ toward(left(d), D))
- `TargetSide(porch)`: ∃d (facing(d) ∧ toward(d, porch)); ∃d (facing(d) ∧ toward(right(d), porch)); ∃d (facing(d) ∧ toward(back(d), porch)); ∃d (facing(d) ∧ toward(left(d), porch))
- `OffsetGap(porch)`: both axes: ∃d (vertical(d) ∧ gap2(d, porch))
- `AheadKind(D)`: wallAhead(); emptyAhead(); D = : ahead(D); ahead(door)
- `OpenToward(porch)`: both axes: ∃d (vertical(d) ∧ toward(d, porch) ∧ open(go(1, d)))
- `SecondToward(porch)`: both axes: ∃d (vertical(d) ∧ gap2(d, porch)); both axes: ∃d (vertical(d) ∧ gap2(d, porch) ∧ open(go(2, d)))
- `ActionSide`: ∃d (facing(d) ∧ along(d)); ∃d (facing(d) ∧ along(right(d))); ∃d (facing(d) ∧ along(back(d))); ∃d (facing(d) ∧ along(left(d)))

### minigrid/reach

| run | name | state features | action features | distance features | second cell | abstract states | unsafe |
|---|---|---|---|---|---|---|---|
| 0 | Door as Waypoint | DoorOpen, AgentWestOfDoor, TargetToward(waypoint), FacingTarget(waypoint), AheadKind(G) | ActionDirection, TurnsToward(waypoint), TurnsAway(waypoint) | 0 | 0 | 93 | 43 |
| 1 | Blocked Waypoint | DoorOpen, AgentSideOfDoor, TargetToward(waypoint), Facing, OpenToward(waypoint), HandEmpty, DoorState | ActionMoveDirection, TurnPreference(waypoint) | 0 | 0 | 248 | 30 |
| 2 | Wide Waypoint | DoorOpen, AgentWestOfDoor, OffsetCap4(waypoint), Facing, OpenNeighbours, AheadPlain, HandEmpty | ActionDirection, UsesDoor | 1 | 0 | 1909 | 43 |
| 3 | Heading and Sides | TargetHere(G), TargetToward(waypoint), FacingSideways(waypoint), OpenAhead, OpenToward(waypoint), DoorOpen, OpenBeside | TurnsToward(waypoint) | 0 | 0 | 244 | 63 |
| 4 | Near Waypoint | OffsetCap2(waypoint), AgentSideOfDoor, OpenToward(waypoint), Facing, AheadKind(G), DoorOpen, HandEmpty | ActionDirection, TurnsToward(waypoint), TurnsAway(waypoint) | 1 | 0 | 849 | 31 |

Best of the five by the rule so far: run 2, **Wide Waypoint**.

- `DoorOpen`: doorOpen()
- `AgentWestOfDoor`: D = E: toward(D, door)
- `OffsetCap4(waypoint)`: D = N, S, W, E: toward(D, waypoint); D = N, S, W, E: gap2(D, waypoint); D = N, S, W, E: gap3(D, waypoint); D = N, S, W, E: gap4(D, waypoint)
- `Facing`: D = N, S, W, E: facing(D)
- `OpenNeighbours`: D = N, S, W, E: open(go(1, D))
- `AheadPlain`: wallAhead(); emptyAhead()
- `HandEmpty`: ¬∃o (holding(o))
- `ActionDirection`: D = N, S, W, E: along(D)
- `UsesDoor`: arg = door

## Dungeon World

| feature | meaning | formulas | states | picks |
|---|---|---|---|---|
| `AheadIsTarget(T)` | T is on the cell ahead | ∃d (facing(d) ∧ at(T, go(1, d))) |  | 10 |
| `DistanceCap3(T)` | steps to T ignoring walls, capped at 3 | ∃l (at(T, l) ∧ within(here, 0, l))<br>∃l (at(T, l) ∧ within(here, 1, l))<br>∃l (at(T, l) ∧ within(here, 2, l)) | distance | 6 |
| `EnemyAgitated(T)` | T is agitated and strikes next | agitated(T) |  | 5 |
| `HealthCap3` | the agent's hit points, capped at 3 | hp(agent) ≥ 1<br>hp(agent) ≥ 2<br>hp(agent) ≥ 3 |  | 5 |
| `HoldingTarget(T)` | T is held | holding(T) |  | 5 |
| `EnemyHealthCap5(T)` | hit points of T, capped at 5 | hp(T) ≥ 1<br>hp(T) ≥ 2<br>hp(T) ≥ 3<br>hp(T) ≥ 4<br>hp(T) ≥ 5 |  | 3 |
| `OpenToward(T)` | the next cell towards T is open, per axis | both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ open(go(1, d))) |  | 3 |
| `TargetAdjacent(T)` | T is one step away | beside(T) |  | 3 |
| `ApproachOpen(T)` | some next cell towards T is open | ∃d (toward(d, T) ∧ open(go(1, d))) |  | 2 |
| `SurvivalMargin(T)` | hit points left after one strike of T, from -1 to 2 | hp(agent) ≥ dmg(T) + 0<br>hp(agent) ≥ dmg(T) + 1<br>hp(agent) ≥ dmg(T) + 2 |  | 2 |
| `TargetAligned(T)` | T is in the agent's row or column | aligned(T) |  | 2 |
| `TargetToward(T)` | in which directions T lies | D = N, S, W, E: toward(D, T) |  | 2 |
| `ThreatCap3` | damage the adjacent agitated enemies do next, capped at 3 | Σo: foe(o) ∧ agitated(o) ∧ beside(o) (dmg(o)) ≥ 1<br>Σo: foe(o) ∧ agitated(o) ∧ beside(o) (dmg(o)) ≥ 2<br>Σo: foe(o) ∧ agitated(o) ∧ beside(o) (dmg(o)) ≥ 3 |  | 2 |
| `DistanceCap4(T)` | steps to T ignoring walls, capped at 4 | ∃l (at(T, l) ∧ within(here, 0, l))<br>∃l (at(T, l) ∧ within(here, 1, l))<br>∃l (at(T, l) ∧ within(here, 2, l))<br>∃l (at(T, l) ∧ within(here, 3, l)) | distance | 1 |
| `EnemyDamage(T)` | hit points one strike of T costs | dmg(T) ≥ 2<br>dmg(T) ≥ 3 |  | 1 |
| `EnemyHealthCap3(T)` | hit points of T, capped at 3 | hp(T) ≥ 1<br>hp(T) ≥ 2<br>hp(T) ≥ 3 |  | 1 |
| `EnemyHealthCap6(T)` | hit points of T, capped at 6 | hp(T) ≥ 1<br>hp(T) ≥ 2<br>hp(T) ≥ 3<br>hp(T) ≥ 4<br>hp(T) ≥ 5<br>hp(T) ≥ 6 |  | 1 |
| `HealthAfterThreat` | hit points left after that damage, from -1 to 3 | hp(agent) ≥ (Σo: foe(o) ∧ agitated(o) ∧ beside(o) (dmg(o))) + 0<br>hp(agent) ≥ (Σo: foe(o) ∧ agitated(o) ∧ beside(o) (dmg(o))) + 1<br>hp(agent) ≥ (Σo: foe(o) ∧ agitated(o) ∧ beside(o) (dmg(o))) + 2<br>hp(agent) ≥ (Σo: foe(o) ∧ agitated(o) ∧ beside(o) (dmg(o))) + 3 |  | 1 |
| `HealthCap4` | the agent's hit points, capped at 4 | hp(agent) ≥ 1<br>hp(agent) ≥ 2<br>hp(agent) ≥ 3<br>hp(agent) ≥ 4 |  | 1 |
| `OffsetCap2(T)` | rows and columns to T, with direction, capped at 2 | D = N, S, W, E: toward(D, T)<br>D = N, S, W, E: gap2(D, T) | distance | 1 |
| `OffsetCap3(T)` | rows and columns to T, with direction, capped at 3 | D = N, S, W, E: toward(D, T)<br>D = N, S, W, E: gap2(D, T)<br>D = N, S, W, E: gap3(D, T) | distance | 1 |
| `OpenNeighbours` | which neighbour cells are open | D = N, S, W, E: open(go(1, D)) |  | 1 |
| `OtherAdjacent(T)` | another living enemy is next to the agent | ∃o (foe(o) ∧ ¬(o = T) ∧ beside(o)) |  | 1 |
| `OtherDamage(T)` | damage all other adjacent enemies can do, capped at 3 | Σo: foe(o) ∧ ¬(o = T) ∧ beside(o) (dmg(o)) ≥ 1<br>Σo: foe(o) ∧ ¬(o = T) ∧ beside(o) (dmg(o)) ≥ 2<br>Σo: foe(o) ∧ ¬(o = T) ∧ beside(o) (dmg(o)) ≥ 3 |  | 1 |
| `OtherThreat(T)` | another agitated enemy is next to the agent | ∃o (foe(o) ∧ ¬(o = T) ∧ agitated(o) ∧ beside(o)) |  | 1 |
| `OtherThreatCount(T)` | number of other agitated enemies next to the agent, up to 2 | ∃≥1 o (foe(o) ∧ ¬(o = T) ∧ agitated(o) ∧ beside(o))<br>∃≥2 o (foe(o) ∧ ¬(o = T) ∧ agitated(o) ∧ beside(o)) |  | 1 |
| `SomeWayOpen(T)` | T is not adjacent and some next cell towards it is open | ¬beside(T) ∧ ∃d (toward(d, T) ∧ open(go(1, d))) |  | 1 |
| `ThreatLethal` | that damage kills the agent | Σo: foe(o) ∧ agitated(o) ∧ beside(o) (dmg(o)) ≥ hp(agent) ∧ Σo: foe(o) ∧ agitated(o) ∧ beside(o) (dmg(o)) ≥ 1 |  | 1 |
| `MovesCloser(T)` (action) | the action's cell is one step closer to T | approach(T) |  | 6 |
| `ActionDirection` (action) | direction of the action's cell, or of the turn | D = N, S, W, E: along(D) |  | 4 |
| `EntersTarget(T)` (action) | the action's cell is T's | at(T, to) |  | 4 |
| `PicksTarget(T)` (action) | the action picks up T | act(pickup) ∧ arg = T |  | 3 |
| `AttacksTarget(T)` (action) | the action attacks T | act(attack) ∧ arg = T |  | 2 |
| `EntersAdjacent(T)` (action) | the action's cell is next to T | act(move) ∧ ∃l (at(T, l) ∧ within(to, 1, l) ∧ ¬(l = to)) | second cell | 2 |
| `EntersAligned(T)` (action) | the action's cell is in T's row or column | act(move) ∧ ∃l (at(T, l) ∧ (¬∃d (vertical(d) ∧ beyond(to, d, l)) ∨ ¬∃d (horizontal(d) ∧ beyond(to, d, l)))) |  | 2 |
| `EntersOpen` (action) | the action's cell is open | open(to) |  | 2 |
| `MoveClass(T)` (action) | the action's cell is T's, blocked, closer to T or other | at(T, to)<br>¬at(T, to) ∧ open(to)<br>¬at(T, to) ∧ open(to) ∧ approach(T) |  | 2 |
| `ActsOnTarget(T)` (action) | the action's object is T | arg = T |  | 1 |
| `AlignsCloser(T)` (action) | it is open, closer to T and in T's row or column | ¬at(T, to) ∧ open(to) ∧ approach(T) ∧ ∃l (at(T, l) ∧ (¬∃d (vertical(d) ∧ beyond(to, d, l)) ∨ ¬∃d (horizontal(d) ∧ beyond(to, d, l)))) |  | 1 |
| `AttackHits(T)` (action) | the agent attacks while it faces T | act(attack) ∧ ∃d (facing(d) ∧ at(T, go(1, d))) |  | 1 |
| `AttackKills` (action) | the attacked enemy has one hit point left | act(attack) ∧ hp(arg) ≥ 1 ∧ ¬(hp(arg) ≥ 2) |  | 1 |
| `AttacksOwner(T)` (action) | the action attacks the enemy that had key T | act(attack) ∧ keyOf(T, arg) |  | 1 |
| `HandlesTarget(T)` (action) | pickup or unlock while the agent faces T | (act(pickup) ∨ act(unlock)) ∧ ∃d (facing(d) ∧ at(T, go(1, d))) |  | 1 |
| `TakesKeyOf(T)` (action) | the action attacks T or picks up its key | act(attack) ∧ arg = T<br>act(pickup) ∧ keyOf(arg, T) |  | 1 |

### dungeon/attack_enemy

| run | name | state features | action features | distance features | second cell | abstract states | unsafe |
|---|---|---|---|---|---|---|---|
| 0 | Duel | DistanceCap4(Enemy), AheadIsTarget(Enemy), EnemyAgitated(Enemy), EnemyHealthCap5(Enemy), HealthCap3, OtherAdjacent(Enemy) | TakesKeyOf(Enemy), MovesCloser(Enemy), EntersAdjacent(Enemy), EntersAligned(Enemy) | 1 | 1 | 144 | 65 |
| 1 | Survival Margin | DistanceCap3(Enemy), AheadIsTarget(Enemy), EnemyHealthCap3(Enemy), EnemyAgitated(Enemy), SurvivalMargin(Enemy), OtherThreat(Enemy), ApproachOpen(Enemy) | MovesCloser(Enemy), EntersTarget(Enemy), ActsOnTarget(Enemy), EntersOpen | 1 | 0 | 108 | 46 |
| 2 | Engagement | AheadIsTarget(Enemy), DistanceCap3(Enemy), TargetAligned(Enemy), EnemyHealthCap5(Enemy), EnemyAgitated(Enemy), HealthCap3 | MoveClass(Enemy), AlignsCloser(Enemy), AttackHits(Enemy) | 1 | 0 | 102 | 47 |
| 3 | Strike Damage | DistanceCap3(Enemy), AheadIsTarget(Enemy), EnemyHealthCap6(Enemy), EnemyAgitated(Enemy), HealthCap4, EnemyDamage(Enemy), OtherThreatCount(Enemy), ApproachOpen(Enemy) | MoveClass(Enemy), AttacksTarget(Enemy) | 1 | 0 | 311 | 96 |
| 4 | Other Damage | EnemyHealthCap5(Enemy), EnemyAgitated(Enemy), SurvivalMargin(Enemy), DistanceCap3(Enemy), TargetAligned(Enemy), AheadIsTarget(Enemy), SomeWayOpen(Enemy), OtherDamage(Enemy) | EntersTarget(Enemy), EntersAdjacent(Enemy), EntersAligned(Enemy), AttacksTarget(Enemy) | 1 | 1 | 373 | 142 |

Best of the five by the rule so far: run 0, **Duel**.

- `DistanceCap4(Enemy)`: ∃l (at(Enemy, l) ∧ within(here, 0, l)); ∃l (at(Enemy, l) ∧ within(here, 1, l)); ∃l (at(Enemy, l) ∧ within(here, 2, l)); ∃l (at(Enemy, l) ∧ within(here, 3, l))
- `AheadIsTarget(Enemy)`: ∃d (facing(d) ∧ at(Enemy, go(1, d)))
- `EnemyAgitated(Enemy)`: agitated(Enemy)
- `EnemyHealthCap5(Enemy)`: hp(Enemy) ≥ 1; hp(Enemy) ≥ 2; hp(Enemy) ≥ 3; hp(Enemy) ≥ 4; hp(Enemy) ≥ 5
- `HealthCap3`: hp(agent) ≥ 1; hp(agent) ≥ 2; hp(agent) ≥ 3
- `OtherAdjacent(Enemy)`: ∃o (foe(o) ∧ ¬(o = Enemy) ∧ beside(o))
- `TakesKeyOf(Enemy)`: act(attack) ∧ arg = Enemy; act(pickup) ∧ keyOf(arg, Enemy)
- `MovesCloser(Enemy)`: approach(Enemy)
- `EntersAdjacent(Enemy)`: act(move) ∧ ∃l (at(Enemy, l) ∧ within(to, 1, l) ∧ ¬(l = to))
- `EntersAligned(Enemy)`: act(move) ∧ ∃l (at(Enemy, l) ∧ (¬∃d (vertical(d) ∧ beyond(to, d, l)) ∨ ¬∃d (horizontal(d) ∧ beyond(to, d, l))))

### dungeon/get_key_in_door

| run | name | state features | action features | distance features | second cell | abstract states | unsafe |
|---|---|---|---|---|---|---|---|
| 0 | Fetch and Place | HoldingTarget(K), OffsetCap2(aim), TargetAdjacent(aim), AheadIsTarget(aim), ThreatCap3, HealthCap3 | ActionDirection, MovesCloser(aim), PicksTarget(K) | 1 | 0 | 131 | 29 |
| 1 | Lethal Threat | HoldingTarget(K), DistanceCap3(aim), AheadIsTarget(aim), OpenNeighbours, ThreatCap3, ThreatLethal, HealthCap3 | MovesCloser(aim), EntersOpen, EntersTarget(aim) | 1 | 0 | 172 | 39 |
| 2 | Clear Way | HoldingTarget(K), TargetAdjacent(aim), AheadIsTarget(aim), TargetToward(aim), OpenToward(aim) | PicksTarget(K), ActionDirection, MovesCloser(aim) | 0 | 0 | 33 | 7 |
| 3 | Offset and Health | HoldingTarget(K), OffsetCap3(aim), AheadIsTarget(aim), TargetAdjacent(aim), OpenToward(aim), HealthCap3 | ActionDirection, MovesCloser(aim), HandlesTarget(aim), AttackKills | 1 | 0 | 131 | 9 |
| 4 | Health after Threat | HoldingTarget(K), TargetToward(aim), DistanceCap3(aim), AheadIsTarget(aim), HealthAfterThreat, OpenToward(aim) | ActionDirection, EntersTarget(aim), PicksTarget(K), AttacksOwner(K) | 1 | 0 | 129 | 14 |

Best of the five by the rule so far: run 3, **Offset and Health**.

- `HoldingTarget(K)`: holding(K)
- `OffsetCap3(aim)`: D = N, S, W, E: toward(D, aim); D = N, S, W, E: gap2(D, aim); D = N, S, W, E: gap3(D, aim)
- `AheadIsTarget(aim)`: ∃d (facing(d) ∧ at(aim, go(1, d)))
- `TargetAdjacent(aim)`: beside(aim)
- `OpenToward(aim)`: both axes: ∃d (vertical(d) ∧ toward(d, aim) ∧ open(go(1, d)))
- `HealthCap3`: hp(agent) ≥ 1; hp(agent) ≥ 2; hp(agent) ≥ 3
- `ActionDirection`: D = N, S, W, E: along(D)
- `MovesCloser(aim)`: approach(aim)
- `HandlesTarget(aim)`: (act(pickup) ∨ act(unlock)) ∧ ∃d (facing(d) ∧ at(aim, go(1, d)))
- `AttackKills`: act(attack) ∧ hp(arg) ≥ 1 ∧ ¬(hp(arg) ≥ 2)

## Office

| feature | meaning | formulas | states | picks |
|---|---|---|---|---|
| `TargetToward(T)` | in which directions T lies | D = N, S, W, E: toward(D, T) |  | 8 |
| `WallsHere` | which sides of the agent's cell have a wall | D = N, S, W, E: wall(here, D) |  | 5 |
| `WallToward(T)` | a wall blocks the next step towards T, per axis | both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ wall(here, d)) |  | 3 |
| `Contact(T)` | T is here, one step away, or neither | at(T, here)<br>beside(T) |  | 2 |
| `OffsetCap2(T)` | rows and columns to T, with direction, capped at 2 | D = N, S, W, E: toward(D, T)<br>D = N, S, W, E: gap2(D, T) | distance | 2 |
| `RunToward(T)` | steps towards T without a wall, up to 2, per axis | both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ ¬wall(here, d))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ ¬wall(here, d) ∧ ¬wall(go(1, d), d)) | second cell | 2 |
| `ClearTowardCount(T)` | steps towards T without a wall and not past T, up to 2 | both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ ¬wall(here, d))<br>both axes: ∃d (vertical(d) ∧ gap2(d, T) ∧ ¬wall(here, d) ∧ ¬wall(go(1, d), d)) | distance | 1 |
| `DistanceCap3(T)` | steps to T ignoring walls, capped at 3 | ∃l (at(T, l) ∧ within(here, 0, l))<br>∃l (at(T, l) ∧ within(here, 1, l))<br>∃l (at(T, l) ∧ within(here, 2, l)) | distance | 1 |
| `ExitsHere` | number of open sides of the agent's cell | ∃≥1 d (¬wall(here, d))<br>∃≥2 d (¬wall(here, d))<br>∃≥3 d (¬wall(here, d))<br>∃≥4 d (¬wall(here, d)) |  | 1 |
| `NeighbourExits` | number of open sides of each neighbour cell | D = N, S, W, E: ∃≥1 e (¬wall(go(1, D), e))<br>D = N, S, W, E: ∃≥2 e (¬wall(go(1, D), e))<br>D = N, S, W, E: ∃≥3 e (¬wall(go(1, D), e))<br>D = N, S, W, E: ∃≥4 e (¬wall(go(1, D), e)) | second cell | 1 |
| `SecondWallToward(T)` | a wall blocks the second step towards T, per axis | both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ wall(go(1, d), d)) | second cell | 1 |
| `WalledNeighbours` | number of neighbour cells with a wall | ∃≥1 d (∃e (wall(go(1, d), e)))<br>∃≥2 d (∃e (wall(go(1, d), e)))<br>∃≥3 d (∃e (wall(go(1, d), e)))<br>∃≥4 d (∃e (wall(go(1, d), e))) | second cell | 1 |
| `ActionDirection` (action) | direction of the action's cell, or of the turn | D = N, S, W, E: along(D) |  | 9 |
| `MovesCloser(T)` (action) | the action's cell is one step closer to T | approach(T) |  | 8 |
| `EntersTarget(T)` (action) | the action's cell is T's | at(T, to) |  | 4 |
| `ExitsEntered` (action) | number of open sides of the action's cell | ∃≥1 d (¬wall(to, d))<br>∃≥2 d (¬wall(to, d))<br>∃≥3 d (¬wall(to, d))<br>∃≥4 d (¬wall(to, d)) | second cell | 1 |
| `KeepsProgress(T)` (action) | from the action's cell another step towards T has no wall | ∃l (at(T, l) ∧ ∃d (beyond(to, d, l) ∧ ¬wall(to, d))) | second cell | 1 |
| `NearestCloser(T)` (action) | the closest cell of T gets closer, stays as close, or neither | ∃m (at(nearest, m) ∧ ∃l (at(T, l) ∧ lessFar(to, l, here, m)))<br>∃m (at(nearest, m) ∧ ∃l (at(T, l) ∧ ¬lessFar(here, m, to, l))) | distance | 1 |
| `RelativeMove(T)` (action) | per axis: no step, towards T, away from it, or T is aligned | both axes: ∃d (vertical(d) ∧ to = next(here, d))<br>both axes: ∃d (vertical(d) ∧ to = next(here, d) ∧ toward(d, T))<br>both axes: ∃d (vertical(d) ∧ to = next(here, d) ∧ toward(back(d), T)) |  | 1 |

### office/pickup

| run | name | state features | action features | distance features | second cell | abstract states | unsafe |
|---|---|---|---|---|---|---|---|
| 0 | Wall Run | TargetToward(firstNearest), RunToward(firstNearest), Contact(firstNearest) | ActionDirection, MovesCloser(firstNearest), EntersTarget(X) | 4 | 0 | 59 | 35 |
| 1 | Compass and Walls | TargetToward(firstNearest), WallsHere | ActionDirection, MovesCloser(firstNearest) | 2 | 0 | 71 | 29 |
| 2 | Second Wall | TargetToward(firstListed), WallToward(firstListed), SecondWallToward(firstListed) | ActionDirection, MovesCloser(firstListed) | 0 | 1 | 47 | 32 |
| 3 | Neighbour Exits | OffsetCap2(firstNearest), WallsHere, NeighbourExits | RelativeMove(firstNearest), EntersTarget(X), ExitsEntered | 2 | 2 | 445 | 31 |
| 4 | Distance and Run | TargetToward(westNearest), DistanceCap3(nearest), WallToward(westNearest), WallsHere, RunToward(westNearest) | ActionDirection, NearestCloser(X) | 5 | 0 | 160 | 39 |

Best of the five by the rule so far: run 3, **Neighbour Exits**.

- `OffsetCap2(firstNearest)`: D = N, S, W, E: toward(D, firstNearest); D = N, S, W, E: gap2(D, firstNearest)
- `WallsHere`: D = N, S, W, E: wall(here, D)
- `NeighbourExits`: D = N, S, W, E: ∃≥1 e (¬wall(go(1, D), e)); D = N, S, W, E: ∃≥2 e (¬wall(go(1, D), e)); D = N, S, W, E: ∃≥3 e (¬wall(go(1, D), e)); D = N, S, W, E: ∃≥4 e (¬wall(go(1, D), e))
- `RelativeMove(firstNearest)`: both axes: ∃d (vertical(d) ∧ to = next(here, d)); both axes: ∃d (vertical(d) ∧ to = next(here, d) ∧ toward(d, firstNearest)); both axes: ∃d (vertical(d) ∧ to = next(here, d) ∧ toward(back(d), firstNearest))
- `EntersTarget(X)`: at(X, to)
- `ExitsEntered`: ∃≥1 d (¬wall(to, d)); ∃≥2 d (¬wall(to, d)); ∃≥3 d (¬wall(to, d)); ∃≥4 d (¬wall(to, d))

### office/deliver

| run | name | state features | action features | distance features | second cell | abstract states | unsafe |
|---|---|---|---|---|---|---|---|
| 0 | Wall Ahead | TargetToward(office), WallToward(office) | ActionDirection, MovesCloser(office) | 0 | 0 | 24 | 19 |
| 1 | Keeps Progress | TargetToward(office), WallsHere | ActionDirection, MovesCloser(office), EntersTarget(office), KeepsProgress(office) | 0 | 1 | 58 | 26 |
| 2 | Exit Count | TargetToward(office), Contact(office), ExitsHere | ActionDirection, MovesCloser(office), EntersTarget(office) | 0 | 0 | 32 | 20 |
| 3 | Clear Run | OffsetCap2(office), ClearTowardCount(office) | ActionDirection, MovesCloser(office) | 2 | 0 | 85 | 28 |
| 4 | Walled Neighbours | TargetToward(office), WallsHere, WalledNeighbours | ActionDirection, MovesCloser(office) | 0 | 1 | 93 | 21 |

Best of the five by the rule so far: run 3, **Clear Run**.

- `OffsetCap2(office)`: D = N, S, W, E: toward(D, office); D = N, S, W, E: gap2(D, office)
- `ClearTowardCount(office)`: both axes: ∃d (vertical(d) ∧ toward(d, office) ∧ ¬wall(here, d)); both axes: ∃d (vertical(d) ∧ gap2(d, office) ∧ ¬wall(here, d) ∧ ¬wall(go(1, d), d))
- `ActionDirection`: D = N, S, W, E: along(D)
- `MovesCloser(office)`: approach(office)

## CraftWorld

| feature | meaning | formulas | states | picks |
|---|---|---|---|---|
| `OffsetCap2(T)` | rows and columns to T, with direction, capped at 2 | D = N, S, W, E: toward(D, T)<br>D = N, S, W, E: gap2(D, T) | distance | 7 |
| `OpenToward(T)` | the next cell towards T is open, per axis | both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ open(go(1, d))) |  | 6 |
| `HeldStatus(T)` | the hand holds nothing, T or something else | holding(T)<br>∃o (holding(o)) |  | 3 |
| `TargetToward(T)` | in which directions T lies | D = N, S, W, E: toward(D, T) |  | 3 |
| `DiagonalOpen(T)` | T is off both axes and the diagonal cell towards it is open | ∃d (vertical(d) ∧ toward(d, T) ∧ ∃e (horizontal(e) ∧ toward(e, T) ∧ open(next(go(1, d), e)))) |  | 2 |
| `HoldingHammer` | the hammer is held | ∃o (holding(o) ∧ hammer(o)) |  | 2 |
| `OpenNeighbours` | which neighbour cells are open | D = N, S, W, E: open(go(1, D)) |  | 2 |
| `TargetPlaced(T)` | T is on the map (not carried) | ∃l (at(T, l)) |  | 2 |
| `AnyOpen` | some neighbour cell is open | ∃d (open(go(1, d))) |  | 1 |
| `BlockerToward(T)` | what blocks the next cell towards T, along the column if possible | ∃d (rowFirst(d, T) ∧ ¬open(go(1, d)))<br>∃d (rowFirst(d, T) ∧ ¬open(go(1, d)) ∧ ∃o (at(o, go(1, d)) ∧ rock(o)))<br>∃d (rowFirst(d, T) ∧ ¬open(go(1, d)) ∧ ∃o (at(o, go(1, d)) ∧ tree(o)))<br>∃d (rowFirst(d, T) ∧ ¬open(go(1, d)) ∧ ¬∃o (at(o, go(1, d)))) |  | 1 |
| `Contact(T)` | T is here, one step away, or neither | at(T, here)<br>beside(T) |  | 1 |
| `DistanceCap3(T)` | steps to T ignoring walls, capped at 3 | ∃l (at(T, l) ∧ within(here, 0, l))<br>∃l (at(T, l) ∧ within(here, 1, l))<br>∃l (at(T, l) ∧ within(here, 2, l)) | distance | 1 |
| `DistanceCap4(T)` | steps to T ignoring walls, capped at 4 | ∃l (at(T, l) ∧ within(here, 0, l))<br>∃l (at(T, l) ∧ within(here, 1, l))<br>∃l (at(T, l) ∧ within(here, 2, l))<br>∃l (at(T, l) ∧ within(here, 3, l)) | distance | 1 |
| `HeldKind` | kind of the held object (CraftWorld) | ∃o (holding(o) ∧ hammer(o))<br>∃o (holding(o) ∧ axe(o))<br>∃o (holding(o) ∧ rock(o))<br>∃o (holding(o) ∧ tree(o))<br>∃o (holding(o) ∧ sticks(o))<br>∃o (holding(o) ∧ wheat(o))<br>∃o (holding(o) ∧ bread(o)) |  | 1 |
| `HoldingAxe` | the hand holds nothing, the axe or something else | ∃o (holding(o))<br>∃o (holding(o) ∧ axe(o)) |  | 1 |
| `KindToward(T)` | kind of the object on the next cell towards T, per axis | both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ ∃o (at(o, go(1, d)) ∧ hammer(o) ∧ standing(o)))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ ∃o (at(o, go(1, d)) ∧ axe(o) ∧ standing(o)))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ ∃o (at(o, go(1, d)) ∧ rock(o) ∧ standing(o)))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ ∃o (at(o, go(1, d)) ∧ tree(o) ∧ standing(o)))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ ∃o (at(o, go(1, d)) ∧ sticks(o) ∧ standing(o)))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ ∃o (at(o, go(1, d)) ∧ wheat(o) ∧ standing(o)))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ ∃o (at(o, go(1, d)) ∧ bread(o) ∧ standing(o))) |  | 1 |
| `OpenRing` | which of the 8 surrounding cells are open | D = N, S, W, E: open(go(1, D))<br>open(next(go(1, N), W))<br>open(next(go(1, N), E))<br>open(next(go(1, S), W))<br>open(next(go(1, S), E)) |  | 1 |
| `OpenTowardCount(T)` | on how many axes the next cell towards T is open | ∃≥1 d (toward(d, T) ∧ open(go(1, d)))<br>∃≥2 d (toward(d, T) ∧ open(go(1, d))) |  | 1 |
| `RockToward(T)` | the next cell towards T is open and has a rock, per axis | both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ open(go(1, d)) ∧ ∃o (rock(o) ∧ at(o, go(1, d)))) |  | 1 |
| `SecondOpenToward(T)` | the second cell towards T is open, per axis | both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ open(go(2, d))) | second cell | 1 |
| `SidePathOpen(T)` | a detour north / south and then towards T is open | D = N, S: open(go(1, D)) ∧ ¬∃e (horizontal(e) ∧ toward(e, T) ∧ ¬open(next(go(1, D), e))) |  | 1 |
| `ActionDirection` (action) | direction of the action's cell, or of the turn | D = N, S, W, E: along(D) |  | 8 |
| `MovesCloser(T)` (action) | the action's cell is one step closer to T | approach(T) |  | 7 |
| `EntersTarget(T)` (action) | the action's cell is T's | at(T, to) |  | 4 |
| `PicksTarget(T)` (action) | the action picks up T | act(pickup) ∧ arg = T |  | 3 |
| `ActsOnTarget(T)` (action) | the action's object is T | arg = T |  | 1 |
| `EntersRock` (action) | the action's cell has a rock | ∃o (rock(o) ∧ at(o, to)) |  | 1 |
| `MovesAway(T)` (action) | the action's cell is one step further from T | recede(T) |  | 1 |
| `ObjectKind` (action) | kind of the action's object (CraftWorld) | hammer(arg)<br>axe(arg)<br>rock(arg)<br>tree(arg)<br>sticks(arg)<br>wheat(arg)<br>bread(arg) |  | 1 |
| `PicksHammer` (action) | the action picks up the hammer | act(pickup) ∧ hammer(arg) |  | 1 |
| `TargetKindEntered` (action) | kind of the object on the action's cell (CraftWorld) | ∃o (at(o, to) ∧ hammer(o) ∧ standing(o))<br>∃o (at(o, to) ∧ axe(o) ∧ standing(o))<br>∃o (at(o, to) ∧ rock(o) ∧ standing(o))<br>∃o (at(o, to) ∧ tree(o) ∧ standing(o))<br>∃o (at(o, to) ∧ sticks(o) ∧ standing(o))<br>∃o (at(o, to) ∧ wheat(o) ∧ standing(o))<br>∃o (at(o, to) ∧ bread(o) ∧ standing(o)) |  | 1 |

### craftworld/pick

| run | name | state features | action features | distance features | second cell | abstract states | unsafe |
|---|---|---|---|---|---|---|---|
| 0 | Close Offset | HeldStatus(P), OffsetCap2(P), OpenToward(P) | PicksTarget(P), ActionDirection, MovesCloser(P) | 1 | 0 | 109 | 9 |
| 1 | Blocker Kinds | HeldKind, TargetPlaced(P), TargetToward(P), DistanceCap4(P), OpenToward(P), KindToward(P) | MovesCloser(P), MovesAway(P), PicksTarget(P), TargetKindEntered | 1 | 0 | 435 | 30 |
| 2 | Axe in Hand | HoldingAxe, TargetPlaced(P), OffsetCap2(P), OpenToward(P) | MovesCloser(P), EntersTarget(P), ActsOnTarget(P) | 1 | 0 | 141 | 33 |
| 3 | Blocker Ahead | HeldStatus(P), OffsetCap2(P), OpenTowardCount(P), BlockerToward(P), AnyOpen | ActionDirection, MovesCloser(P), PicksTarget(P) | 1 | 0 | 122 | 9 |
| 4 | Offset and Walls | OffsetCap2(P), HeldStatus(P), OpenNeighbours | ActionDirection, MovesCloser(P) | 1 | 0 | 265 | 10 |

Best of the five by the rule so far: run 4, **Offset and Walls**.

- `OffsetCap2(P)`: D = N, S, W, E: toward(D, P); D = N, S, W, E: gap2(D, P)
- `HeldStatus(P)`: holding(P); ∃o (holding(o))
- `OpenNeighbours`: D = N, S, W, E: open(go(1, D))
- `ActionDirection`: D = N, S, W, E: along(D)
- `MovesCloser(P)`: approach(P)

### craftworld/go_to

| run | name | state features | action features | distance features | second cell | abstract states | unsafe |
|---|---|---|---|---|---|---|---|
| 0 | Open Ring | OffsetCap2(P), HoldingHammer, OpenRing | ActionDirection, MovesCloser(P), EntersTarget(P), PicksHammer | 1 | 0 | 247 | 0 |
| 1 | Diagonal Step | OffsetCap2(P), OpenNeighbours, DiagonalOpen(P) | ActionDirection | 1 | 0 | 152 | 0 |
| 2 | Two Steps Ahead | OffsetCap2(P), OpenToward(P), DiagonalOpen(P), SecondOpenToward(P) | ActionDirection, MovesCloser(P), EntersTarget(P) | 1 | 1 | 102 | 0 |
| 3 | Side Path | TargetToward(P), HoldingHammer, DistanceCap3(P), OpenToward(P), SidePathOpen(P) | ActionDirection | 1 | 0 | 83 | 3 |
| 4 | Rock Ahead | TargetToward(P), Contact(P), OpenToward(P), RockToward(P) | ActionDirection, EntersTarget(P), EntersRock, ObjectKind | 0 | 0 | 35 | 3 |

Best of the five by the rule so far: run 0, **Open Ring**.

- `OffsetCap2(P)`: D = N, S, W, E: toward(D, P); D = N, S, W, E: gap2(D, P)
- `HoldingHammer`: ∃o (holding(o) ∧ hammer(o))
- `OpenRing`: D = N, S, W, E: open(go(1, D)); open(next(go(1, N), W)); open(next(go(1, N), E)); open(next(go(1, S), W)); open(next(go(1, S), E))
- `ActionDirection`: D = N, S, W, E: along(D)
- `MovesCloser(P)`: approach(P)
- `EntersTarget(P)`: at(P, to)
- `PicksHammer`: act(pickup) ∧ hammer(arg)

## Gold Miner

| feature | meaning | formulas | states | picks |
|---|---|---|---|---|
| `NeighbourRock` | each neighbour cell: soft rock, hard rock, no rock or outside | D = N, S, W, E: soft(go(1, D))<br>D = N, S, W, E: hard(go(1, D))<br>D = N, S, W, E: inside(go(1, D)) |  | 12 |
| `HeldTool` | kind of the held object (Gold Miner) | ∃o (holding(o) ∧ laser(o))<br>∃o (holding(o) ∧ bomb(o))<br>∃o (holding(o) ∧ gold(o)) |  | 11 |
| `TargetToward(T)` | in which directions T lies | D = N, S, W, E: toward(D, T) |  | 9 |
| `TargetPlaced(T)` | T is on the map (not carried) | ∃l (at(T, l)) |  | 7 |
| `OffsetCap2(T)` | rows and columns to T, with direction, capped at 2 | D = N, S, W, E: toward(D, T)<br>D = N, S, W, E: gap2(D, T) | distance | 5 |
| `RockAtTarget(T)` | T's cell: carried, outside the window, soft, hard or no rock | ∃l (at(T, l))<br>∃l (at(T, l) ∧ near5x5(l))<br>∃l (at(T, l) ∧ near5x5(l) ∧ soft(l))<br>∃l (at(T, l) ∧ near5x5(l) ∧ hard(l)) | distance | 5 |
| `TargetAdjacent(T)` | T is one step away | beside(T) |  | 4 |
| `TargetHere(T)` | T is on the agent's cell | at(T, here) |  | 3 |
| `HeldStatus(T)` | the hand holds nothing, T or something else | holding(T)<br>∃o (holding(o)) |  | 2 |
| `HoldingLaser` | the laser is held | ∃o (holding(o) ∧ laser(o)) |  | 2 |
| `OffsetCap3(T)` | rows and columns to T, with direction, capped at 3 | D = N, S, W, E: toward(D, T)<br>D = N, S, W, E: gap2(D, T)<br>D = N, S, W, E: gap3(D, T) | distance | 2 |
| `RockTowardTarget(T)` | the next cell towards T, per axis: soft, hard or no rock | both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ soft(go(1, d)))<br>both axes: ∃d (vertical(d) ∧ toward(d, T) ∧ hard(go(1, d))) |  | 2 |
| `BombOffset` | exact offset of the bomb supply within the 5x5 window, unless a bomb is held | ¬∃o (holding(o) ∧ bomb(o)) ∧ ∃l (at(Bomb, l) ∧ near5x5(l))<br>D = N, S, W, E: ¬∃o (holding(o) ∧ bomb(o)) ∧ ∃l (at(Bomb, l) ∧ near5x5(l)) ∧ toward(D, Bomb)<br>D = N, S, W, E: ¬∃o (holding(o) ∧ bomb(o)) ∧ ∃l (at(Bomb, l) ∧ near5x5(l)) ∧ gap2(D, Bomb) | distance | 1 |
| `DistanceCap3(T)` | steps to T ignoring walls, capped at 3 | ∃l (at(T, l) ∧ within(here, 0, l))<br>∃l (at(T, l) ∧ within(here, 1, l))<br>∃l (at(T, l) ∧ within(here, 2, l)) | distance | 1 |
| `DistanceCap4(T)` | steps to T ignoring walls, capped at 4 | ∃l (at(T, l) ∧ within(here, 0, l))<br>∃l (at(T, l) ∧ within(here, 1, l))<br>∃l (at(T, l) ∧ within(here, 2, l))<br>∃l (at(T, l) ∧ within(here, 3, l)) | distance | 1 |
| `DistanceFrom1Cap4(T)` | steps to T ignoring walls: at most 1, 2, 3 or more | ∃l (at(T, l) ∧ within(here, 1, l))<br>∃l (at(T, l) ∧ within(here, 2, l))<br>∃l (at(T, l) ∧ within(here, 3, l)) | distance | 1 |
| `HardRockEast` | number of hard rocks in the part of the window to the east, capped at 3 | ∃≥1 l (at(eastPart, l) ∧ hard(l))<br>∃≥2 l (at(eastPart, l) ∧ hard(l))<br>∃≥3 l (at(eastPart, l) ∧ hard(l)) | second cell | 1 |
| `HoldingTarget(T)` | T is held | holding(T) |  | 1 |
| `RockCount4` | number of rocks on the 8 surrounding cells, capped at 4 | ∃≥1 l (at(ring, l) ∧ rocky(l))<br>∃≥2 l (at(ring, l) ∧ rocky(l))<br>∃≥3 l (at(ring, l) ∧ rocky(l))<br>∃≥4 l (at(ring, l) ∧ rocky(l)) |  | 1 |
| `RockMajorStep(T)` | rock on the next cell along the longer axis to T | ∃d (majorRow(d, T) ∧ soft(go(1, d)))<br>∃d (majorRow(d, T) ∧ hard(go(1, d))) | distance | 1 |
| `RockRun(T)` | rocks on the two next cells to the east, and north or south towards T | D = E: rocky(go(1, D)) ∨ rocky(go(2, D))<br>D = E: rocky(go(1, D)) ∧ rocky(go(2, D))<br>∃d (vertical(d) ∧ toward(d, T) ∧ (rocky(go(1, d)) ∨ rocky(go(2, d))))<br>∃d (vertical(d) ∧ toward(d, T) ∧ rocky(go(1, d)) ∧ rocky(go(2, d))) | second cell | 1 |
| `SoftRockEast` | number of soft rocks in the part of the window to the east, capped at 3 | ∃≥1 l (at(eastPart, l) ∧ soft(l))<br>∃≥2 l (at(eastPart, l) ∧ soft(l))<br>∃≥3 l (at(eastPart, l) ∧ soft(l)) | second cell | 1 |
| `WindowOffset(T)` | exact offset of T within the 5x5 window, else far | ∃l (at(T, l) ∧ near5x5(l))<br>D = N, S, W, E: ∃l (at(T, l) ∧ near5x5(l)) ∧ toward(D, T)<br>D = N, S, W, E: ∃l (at(T, l) ∧ near5x5(l)) ∧ gap2(D, T) | distance | 1 |
| `ActionDirection` (action) | direction of the action's cell, or of the turn | D = N, S, W, E: along(D) |  | 12 |
| `RockAhead` (action) | the action's cell: soft, hard or no rock, or outside | soft(to)<br>hard(to)<br>inside(to) |  | 11 |
| `EntersTarget(T)` (action) | the action's cell is T's | at(T, to) |  | 9 |
| `MovesCloser(T)` (action) | the action's cell is one step closer to T | approach(T) |  | 8 |
| `ActsOnTarget(T)` (action) | the action's object is T | arg = T |  | 7 |
| `ToolKind` (action) | kind of the action's object (Gold Miner) | laser(arg)<br>bomb(arg)<br>gold(arg) |  | 7 |
| `MovesAway(T)` (action) | the action's cell is one step further from T | recede(T) |  | 5 |
| `TurnsAway(T)` (action) | the agent turns or steps in a direction away from T | ∃d (along(d) ∧ toward(back(d), T)) |  | 2 |
| `TurnsToward(T)` (action) | the agent turns or steps in a direction towards T | ∃d (along(d) ∧ toward(d, T)) |  | 2 |
| `DrillAxis` (action) | for move and fire: whether the cell is in the row or the column | both axes: (act(move) ∨ act(fire)) ∧ ∃d (vertical(d) ∧ to = next(here, d)) |  | 1 |
| `DrillCloser(T)` (action) | for move and fire: the cell is closer to T | (act(move) ∨ act(fire)) ∧ approach(T) |  | 1 |
| `DrillRock` (action) | for move and fire: soft, hard or no rock | (act(move) ∨ act(fire)) ∧ soft(to)<br>(act(move) ∨ act(fire)) ∧ hard(to)<br>(act(move) ∨ act(fire)) ∧ inside(to) |  | 1 |
| `DrillTarget(T)` (action) | for move and fire: the cell is T's | (act(move) ∨ act(fire)) ∧ at(T, to) |  | 1 |
| `StepCloser(T)` (action) | a move to a cell closer to T | act(move) ∧ approach(T) |  | 1 |

### goldminer/get

| run | name | state features | action features | distance features | second cell | abstract states | unsafe |
|---|---|---|---|---|---|---|---|
| 0 | Distance and Laser | HeldStatus(X), TargetToward(X), DistanceCap3(X), HoldingLaser, TargetHere(Laser), NeighbourRock | ActionDirection, ActsOnTarget(X), MovesCloser(X), MovesAway(X), RockAhead | 1 | 0 | 422 | 23 |
| 1 | Compass and Rock | HeldTool, TargetHere(X), NeighbourRock, TargetToward(X) | ActionDirection, MovesCloser(X), ActsOnTarget(X) | 0 | 0 | 232 | 21 |
| 2 | Gold Aware | HeldStatus(X), TargetPlaced(X), TargetToward(X), NeighbourRock, TargetToward(Gold) | ActionDirection, ActsOnTarget(X), RockAhead, MovesCloser(X), MovesAway(X), EntersTarget(Gold) | 0 | 0 | 281 | 30 |
| 3 | Rock Count | HoldingTarget(X), TargetToward(X), NeighbourRock, RockCount4, TargetAdjacent(Gold), HeldTool | TurnsToward(X), TurnsAway(X), RockAhead, ActsOnTarget(X), EntersTarget(Gold) | 0 | 0 | 401 | 58 |
| 4 | Tool and Offset | HeldTool, TargetPlaced(X), OffsetCap2(X), NeighbourRock | ActionDirection, ActsOnTarget(X), MovesCloser(X), RockAhead | 1 | 0 | 322 | 20 |

Best of the five by the rule so far: run 4, **Tool and Offset**.

- `HeldTool`: ∃o (holding(o) ∧ laser(o)); ∃o (holding(o) ∧ bomb(o)); ∃o (holding(o) ∧ gold(o))
- `TargetPlaced(X)`: ∃l (at(X, l))
- `OffsetCap2(X)`: D = N, S, W, E: toward(D, X); D = N, S, W, E: gap2(D, X)
- `NeighbourRock`: D = N, S, W, E: soft(go(1, D)); D = N, S, W, E: hard(go(1, D)); D = N, S, W, E: inside(go(1, D))
- `ActionDirection`: D = N, S, W, E: along(D)
- `ActsOnTarget(X)`: arg = X
- `MovesCloser(X)`: approach(X)
- `RockAhead`: soft(to); hard(to); inside(to)

### goldminer/reach

| run | name | state features | action features | distance features | second cell | abstract states | unsafe |
|---|---|---|---|---|---|---|---|
| 0 | Laser and Gold | HeldTool, OffsetCap2(G), TargetAdjacent(G), NeighbourRock, TargetPlaced(Laser), OffsetCap2(Laser) | ActionDirection, RockAhead, ToolKind, MovesCloser(G), MovesAway(G), EntersTarget(G) | 2 | 0 | 48 | 2 |
| 1 | Rock to the East | HeldTool, TargetToward(G), TargetAdjacent(G), NeighbourRock, SoftRockEast, HardRockEast | ActionDirection, EntersTarget(G), ToolKind | 0 | 2 | 104 | 0 |
| 2 | Rock on the Way | HeldTool, TargetToward(G), DistanceFrom1Cap4(G), RockTowardTarget(G) | DrillAxis, DrillCloser(G), DrillRock, DrillTarget(G) | 1 | 0 | 26 | 2 |
| 3 | Rock Runs | OffsetCap3(G), TargetPlaced(Laser), OffsetCap3(Laser), NeighbourRock, RockRun(G) | ActionDirection, MovesCloser(G) | 2 | 1 | 69 | 0 |
| 4 | Front Rock | HoldingLaser, TargetAdjacent(G), TargetToward(G), RockTowardTarget(G) | TurnsToward(G), TurnsAway(G), RockAhead, EntersTarget(G), ToolKind | 0 | 0 | 19 | 3 |

Best of the five by the rule so far: run 3, **Rock Runs**.

- `OffsetCap3(G)`: D = N, S, W, E: toward(D, G); D = N, S, W, E: gap2(D, G); D = N, S, W, E: gap3(D, G)
- `TargetPlaced(Laser)`: ∃l (at(Laser, l))
- `OffsetCap3(Laser)`: D = N, S, W, E: toward(D, Laser); D = N, S, W, E: gap2(D, Laser); D = N, S, W, E: gap3(D, Laser)
- `NeighbourRock`: D = N, S, W, E: soft(go(1, D)); D = N, S, W, E: hard(go(1, D)); D = N, S, W, E: inside(go(1, D))
- `RockRun(G)`: D = E: rocky(go(1, D)) ∨ rocky(go(2, D)); D = E: rocky(go(1, D)) ∧ rocky(go(2, D)); ∃d (vertical(d) ∧ toward(d, G) ∧ (rocky(go(1, d)) ∨ rocky(go(2, d)))); ∃d (vertical(d) ∧ toward(d, G) ∧ rocky(go(1, d)) ∧ rocky(go(2, d)))
- `ActionDirection`: D = N, S, W, E: along(D)
- `MovesCloser(G)`: approach(G)

### goldminer/mine

| run | name | state features | action features | distance features | second cell | abstract states | unsafe |
|---|---|---|---|---|---|---|---|
| 0 | Gold and Rock | OffsetCap2(G), RockAtTarget(G), HeldTool, NeighbourRock | MovesCloser(G), MovesAway(G), EntersTarget(G), RockAhead, ActionDirection, ToolKind | 2 | 0 | 951 | 246 |
| 1 | Tools in View | HeldTool, OffsetCap3(G), RockAtTarget(G), NeighbourRock, TargetPlaced(Laser), WindowOffset(Laser), BombOffset | ActionDirection, ActsOnTarget(G), RockAhead, MovesCloser(G), MovesAway(G), EntersTarget(G), ToolKind | 4 | 0 | 6867 | 721 |
| 2 | Offset and Rock | HeldTool, OffsetCap2(G), RockAtTarget(G), NeighbourRock | ActionDirection, ActsOnTarget(G), RockAhead | 2 | 0 | 951 | 246 |
| 3 | Tool Distances | HeldTool, TargetPlaced(G), TargetToward(G), DistanceCap4(G), RockAtTarget(G), RockMajorStep(G), TargetPlaced(Laser), DistanceCap4(Laser), DistanceCap4(Bomb) | ActionDirection, StepCloser(G), RockAhead, EntersTarget(G), ToolKind | 5 | 0 | 1611 | 527 |
| 4 | Bomb Supply | HeldTool, OffsetCap2(G), RockAtTarget(G), TargetHere(G), NeighbourRock, TargetPlaced(Bomb), TargetToward(Bomb) | ActionDirection, EntersTarget(G), RockAhead, ToolKind | 2 | 0 | 1180 | 242 |

Best of the five by the rule so far: run 1, **Tools in View**.

- `HeldTool`: ∃o (holding(o) ∧ laser(o)); ∃o (holding(o) ∧ bomb(o)); ∃o (holding(o) ∧ gold(o))
- `OffsetCap3(G)`: D = N, S, W, E: toward(D, G); D = N, S, W, E: gap2(D, G); D = N, S, W, E: gap3(D, G)
- `RockAtTarget(G)`: ∃l (at(G, l)); ∃l (at(G, l) ∧ near5x5(l)); ∃l (at(G, l) ∧ near5x5(l) ∧ soft(l)); ∃l (at(G, l) ∧ near5x5(l) ∧ hard(l))
- `NeighbourRock`: D = N, S, W, E: soft(go(1, D)); D = N, S, W, E: hard(go(1, D)); D = N, S, W, E: inside(go(1, D))
- `TargetPlaced(Laser)`: ∃l (at(Laser, l))
- `WindowOffset(Laser)`: ∃l (at(Laser, l) ∧ near5x5(l)); D = N, S, W, E: ∃l (at(Laser, l) ∧ near5x5(l)) ∧ toward(D, Laser); D = N, S, W, E: ∃l (at(Laser, l) ∧ near5x5(l)) ∧ gap2(D, Laser)
- `BombOffset`: ¬∃o (holding(o) ∧ bomb(o)) ∧ ∃l (at(Bomb, l) ∧ near5x5(l)); D = N, S, W, E: ¬∃o (holding(o) ∧ bomb(o)) ∧ ∃l (at(Bomb, l) ∧ near5x5(l)) ∧ toward(D, Bomb); D = N, S, W, E: ¬∃o (holding(o) ∧ bomb(o)) ∧ ∃l (at(Bomb, l) ∧ near5x5(l)) ∧ gap2(D, Bomb)
- `ActionDirection`: D = N, S, W, E: along(D)
- `ActsOnTarget(G)`: arg = G
- `RockAhead`: soft(to); hard(to); inside(to)
- `MovesCloser(G)`: approach(G)
- `MovesAway(G)`: recede(G)
- `EntersTarget(G)`: at(G, to)
- `ToolKind`: laser(arg); bomb(arg); gold(arg)
