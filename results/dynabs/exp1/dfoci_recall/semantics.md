# Semantics checks on the stored rows (1d, final rows, all runs)

## Box World `agent-at(X)` against `at(agent,L)`

Values of `agent-at` in the rows' current states (both operators): `(('cell',),)` 1000613

- pick_key: (at(agent,L) changes, agent-at changes) -> (False, False): 101795, (True, False): 363385
- unlock: (at(agent,L) changes, agent-at changes) -> (False, False): 89404, (True, False): 446029

## Box World `neighbor(Dir,C)`: values of C in `neighbor(Dir,Sensed)` (pick_key rows; keys and locks appear in the `neighbor(Dir,K)` / `neighbor(Dir,Lock)` columns)

`cell` 2549002, `wall` 795329

- pick_key: `direction(K,Dir)` changes in 136468 of 465180 rows; in 136468 of the 363385 rows where the agent moves; never without a move: True
- unlock: `direction(L,Dir)` changes in 146598 of 535433 rows; in 146598 of the 446029 rows where the agent moves; never without a move: True

## Taxi `pickup(P)`: another waiting passenger at the taxi's cell

Pickup actions with the taxi empty at P's cell (2-3 passengers, stored example transitions of the final rows). The runs use `TaxiSetup()` defaults (`distinct_pickups=True`): no two passengers wait at one depot, so the environment's lowest-numbered rule is never reached.

| other waiting passenger at the cell | P picked up | count |
|---|---|---|
| none | True | 240 |
