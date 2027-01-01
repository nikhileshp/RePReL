# What each step finds, and what the saved candidates read

Questions (Nick, Jan 1): could the LLM use only Initialize's predicates, and does Refine drop too many?
No LLM call and no policy run. 960 saved candidates of the current main runs ("around", Taxi "through";
16 operators, 5 runs, 12 candidates each).

**This is after the fact.** The candidates were written with Refine's paragraph in the prompt and with
the full state. The groups show whether a restriction leaves usable candidates, not what the LLM would
write under one.

## The sets

| operator | Initialize | model-irrelevant set | dropped with the never-optimal actions | added by the equal-Q* step across maps | removed actions |
|---|---|---|---|---|---|
| taxi/pickup | `at(P)`, `at(taxi)`, `delivered(P)`, `in(P,taxi)` | `at(P)`, `at(Q)`, `at(taxi)`, `delivered(Q)`, `wall` | `at(Q)`, `delivered(Q)` | none | `drop(P)`, `drop(Q)`, `pickup(Q)` |
| taxi/drop | `at(taxi)`, `dest(P)`, `in(P,taxi)` | `at(taxi)`, `dest(P)`, `wall` | none | none | `drop(Q)`, `pickup(P)`, `pickup(Q)` |
| boxworld/pick_key | `at(K)`, `locked(K)`, `own(K)` | `at(K)`, `at(Lock)`, `at(agent)` | none | none | none |
| boxworld/unlock | `at(L)`, `color(Key,Colour)`, `color(L,Colour)`, `inside(L,Key)`, `own(Key)` | `at(L)`, `at(agent)` | none | none | none |
| minigrid/pickup | `at(X)`, `carrying(X)` | `at(agent)`, `facing` | none | `at(Q)`, `at(X)` | `pickup(Q)` |
| minigrid/unlock | `carrying(Item)`, `color(D,Color)`, `color(Item,Color)`, `locked(D)`, `shape(Item,key)` | `at(agent)`, `facing` | none | `at(Item)`, `wall` | `drop(Q)` |
| minigrid/reach | `at(G)` | `at(Item)`, `at(agent)`, `facing`, `open(door)` | none | `wall` | none |
| dungeon/attack_enemy | `at(E)`, `dead(E)`, `key_of(Key,E)` | `agitated(E)`, `agitated(Q)`, `at(Key)`, `at(agent)`, `facing`, `holding(Key)`, `hp(E)`, `hp(Q)`, `hp(agent)` | `holding(Key)` | `at(E)`, `kind(E)`, `kind(Q)` | `unlock(Q)` |
| dungeon/get_key_in_door | `dead(Enemy)`, `in_door(K)`, `key_of(K,Enemy)` | `agitated(Enemy)`, `at(Q)`, `at(agent)`, `facing`, `holding(K)`, `holding(Q)`, `hp(Enemy)`, `hp(agent)` | none | `at(Enemy)`, `at(K)`, `kind(Enemy)` | none |
| office/pickup | `at(X)`, `at(agent)`, `with(X)` | `at(agent)` | none | `at(Q)` | none |
| office/deliver | `at(agent)`, `office`, `with(X)` | `at(agent)` | none | `at(Q)` | none |
| craftworld/pick | `at(P)`, `holding(P)` | `at(Axe)`, `at(Sticks)`, `at(agent)`, `baked(Wheat)`, `chopped(Tree)`, `holding(Axe)`, `holding(Sticks)` | none | `at(P)`, `at(Wheat)` | none |
| craftworld/go_to | `at(P)`, `built(P)`, `holding(Hammer)` | `at(agent)` | none | `at(P)`, `at(Wheat)` | `drop(Q)` |
| goldminer/get | `at(X)`, `holding(X)` | `at(Q)`, `at(agent)`, `hard_rock`, `holding(Q)`, `soft_rock` | none | `at(X)` | `fire(east)`, `fire(north)`, `fire(south)` |
| goldminer/reach | `at(G)`, `holding(Tool)` | `at(agent)`, `hard_rock`, `soft_rock` | none | none | `putdown(Q)` |
| goldminer/mine | `at(G)` | `at(Tool)`, `at(agent)`, `hard_rock`, `holding(Tool)`, `soft_rock` | none | `at(G)` | `detonate(west)` |

The a* set, which is in the prompts = model-irrelevant set, minus the fourth column, plus the fifth. Action
predicates: both sets have all action names with P or another object Q, and the direction, apart from the
removed actions. The sets of the seven domains come from the same data as the prompts' sets (Gold Miner sampled,
the others every transition). The model-irrelevant test compares transitions within one map only in the
grid domains; in Taxi (4 wall layouts) and Box World (4 layouts) the saved stages already compare across maps, so their sets here are the
sets from the comparison across maps.

* Removing never-optimal actions drops a state predicate in 2 of 16 operators (Taxi pickup, Dungeon
  attack_enemy). No usable candidate reads any of them.
* Facts that do not change within a map, or that other facts give away on the training maps, are missing:
  the other enemy's cell in attack_enemy, the door's cell in get_key_in_door (one cell in all 15 training
  problems), the office's cell in deliver, the door's cell in MiniGrid unlock, the goal's cell in MiniGrid
  reach and the gold's cell in Gold Miner reach.
* Comparing across maps does not repair this: for attack_enemy that test passes without at(Q), because
  the other predicates give it away in the 15 training problems (`sets/dungeon_attack_enemy.json`,
  before_across; not run to the end for Gold Miner mine).

## What the candidates read

`read_predicates.py` runs each candidate on 240 training states and records every value that it takes from the
state. A read counts even if the result would be the same without it. The given distance, the neighbor
relation, the free cells, MiniGrid's "ahead" and the types of objects are not counted; all but one candidate use the
distance, so counted as outside they would leave no group. Usable = success of at least .98 on the validation
maps. The last columns pick per run as in the main runs, only among the allowed candidates; a run without one
counts 0. No final-map score was computed for a new pick.

| allowed to read | candidates | usable | runs with a pick, of 80 | validation success |
|---|---|---|---|---|
| Initialize's set | 179 | 159 | 17 | .21 |
| Initialize's set, the agent's cell and direction | 405 | 369 | 52 | .62 |
| the prompt's a* set | 390 | 336 | 45 | .56 |
| both sets | 606 | 495 | 60 | .74 |
| both sets, each predicate for every object | 878 | 712 | 79 | .98 |
| everything (the main runs) | 960 | 786 | 80 | .99 |

Last but one row: if at(E) is in a set, at of every object may be read. Per operator: `groups.txt`.

Repeat: `read_predicates <domain> <operator> results/studies/refine_sets/reads`, then
`python results/studies/refine_sets/groups.py`; the sets: `refine_stages.py <domain> <operator>`.

## Comparing across training problems (Nick, Jan 1, 17:31 UTC)

Refine on transitions of different training problems together, before any action is removed (`sets/*.json`, before_across).

* It finds the target's own cell in MiniGrid unlock and reach, MiniGrid and Office pickup, Office deliver and CraftWorld go_to and pick.
  Gold Miner reach still lacks the gold's cell. Gold Miner mine was not finished. Taxi and Box World already compare this way.
* Dungeon attack_enemy lacks at(Q) with the present 15 problems. With 27 problems (three placements per pair of enemy types) Refine adds it
  (`vary/`). It needs two problems with the same E in the same cell and Q in different cells. For random placements the chance is 0 with 15
  problems, .38 with 27, .66 with 33, .92 with 45 and 1.00 with 57 (`chance.txt`; agrees with the full data in all 8 cases tried).
* Dungeon get_key_in_door: the door is in one fixed cell in the small and in the large room. With 15 problems and two door cells, Refine adds
  at(door) in both draws tried; with the present cell only it cannot.

`vary.py` uses at most 60,000 transitions, `need.py` all of them. Placements beyond the training set use seeds of no other set.
