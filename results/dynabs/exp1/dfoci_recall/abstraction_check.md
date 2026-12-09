# Do the action edges change any D-FOCI abstraction?

Each spec is changed as the figure is: the action (`move(Dir)` / `move(D)`) added to every operator statement, and for Taxi `pickup(P)` a statement `{at(P,L), at(taxi,L1), move(Dir)} -> at(P,L)`. `DFOCIAbstraction` projects a state onto its deduplicated patterns; `move` atoms never occur in a state, so equal non-`move` pattern sets give identical abstractions.

| spec | operator | patterns before | after | equal apart from move | predicates kept (before = after) |
|---|---|---|---|---|---|
| taxi | pickup | 5 | 5 | yes | at, in, wall |
| taxi | drop | 6 | 6 | yes | at, delivered, dest, in, wall |
| office_table1 | pickup | 4 | 4 | yes | at, with |
| office_table1 | deliver | 5 | 5 | yes | at, delivered, office, with |
| boxworld_table1 | pick_key | 5 | 5 | yes | agent-at, direction, neighbor, own |
| boxworld_table1 | unlock | 5 | 5 | yes | agent-at, direction, neighbor, open |
| office | pickup | 6 | 6 | yes | at, plant, wall, with |
| office | deliver | 7 | 7 | yes | at, delivered, office, plant, wall, with |
| boxworld | pick_key | 5 | 5 | yes | agent-at, direction, neighbor, own |
| boxworld | unlock | 5 | 5 | yes | agent-at, direction, neighbor, open |
