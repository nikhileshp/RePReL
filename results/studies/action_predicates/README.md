# Refine with action predicates and without object names

Blocksworld and Hanoi are left out for now. No LLM call and no policy was rerun here.

**What changed in the code**

1. Refine starts in every domain from the action predicates over the operator's object P and any
   other object Q (`pickup(P)`, `pickup(Q)`, `drop(P)`, ...) and never merges the two. Before,
   MiniGrid, Dungeon World, Office, CraftWorld and Gold Miner started from the action's name.
2. No predicate names an object whose type varies between instances. Before, a type with one object
   in all training instances was a constant (`at(sticks_1,Location)`), the values of a predicate over
   another type held names (`chopped(Tree)` = tree_2), and Logistics could name a box in an action.
   The agent, the taxi, the truck, doors, Gold Miner's laser, bomb and gold stay constants.
3. The columns that tell a removed action from the others stay in psi, so that the removal can be
   carried out on a new instance (Logistics lost them before).
4. A predicate that holds only where the operator ends, such as `holding(P)` for CraftWorld's pick,
   is now part of the planning description's start. It was missing, so that start was empty.

An action predicate is kept for every action of the domain; in a state the agent still chooses among
the applicable ones.

**Result** (training data of `prompt_ablation`: Gold Miner sampled, the others every transition)

| operator | state predicates | abstract states, before / now | unsafe, before / now |
|---|---|---|---|
| taxi/pickup | at(P,Location), at(taxi,Location), wall(Location,Dir) | 232 / 232 | 0 / 0 |
| taxi/drop | at(taxi,Location), dest(P,Location), wall(Location,Dir) | 232 / 232 | 0 / 0 |
| boxworld/pick_key | at(K,Location), at(agent,Location), at(Lock,Location) | 4240 / 4240 | 0 / 0 |
| boxworld/unlock | at(L,Location), at(agent,Location) | 264 / 264 | 0 / 0 |
| minigrid/pickup | facing(Dir), at(agent,Location), at(X,Location), at(Q,Location) | 1396 / 1396 | 0 / 0 |
| minigrid/unlock | facing(Dir), at(agent,Location), wall(Location), at(Item,Location) | 1648 / 1648 | 0 / 0 |
| minigrid/reach | open(door), facing(Dir), at(agent,Location), at(Item,Location), wall(Location) | 22964 / 16944 | 0 / 0 |
| dungeon/attack_enemy | at(agent,Location), facing(agent,Dir), hp(E,Level), agitated(E), hp(agent,Level), hp(Q,Level), agitated(Q), at(Key,Location), at(E,Location), kind(E,Kind), kind(Q,Kind) | 13981 / 13981 | 0 / 0 |
| dungeon/get_key_in_door | at(agent,Location), facing(agent,Dir), hp(Enemy,Level), agitated(Enemy), hp(agent,Level), holding(K), at(Q,Location), holding(Q), at(K,Location), at(Enemy,Location), kind(Enemy,Kind) | 3195 / 5356 | 0 / 0 |
| office/pickup | at(agent,Location), at(X,Location) | 1280 / 1280 | 0 / 0 |
| office/deliver | at(agent,Location), office(Location) | 428 / 428 | 0 / 0 |
| craftworld/pick | at(agent,Location), holding(Sticks), at(Sticks,Location), holding(Axe), at(Axe,Location), chopped(Tree), baked(Wheat), at(P,Location), at(Wheat,Location) | 17127 / 24255 | 0 / 18 |
| craftworld/go_to | at(agent,Location), at(P,Location), at(Wheat,Location) | 784 / 784 | 0 / 0 |
| goldminer/get | at(agent,Location), soft_rock(Location), at(Q,Location), hard_rock(Location), holding(Q), at(X,Location) | 5792 / 5792 | 0 / 0 |
| goldminer/reach | at(agent,Location), soft_rock(Location), hard_rock(Location) | 238 / 238 | 0 / 0 |
| goldminer/mine | at(agent,Location), soft_rock(Location), at(Tool,Location), hard_rock(Location), holding(Tool), at(G,Location) | 49024 / 49024 | 216 / 216 |
| logistics/load | at(B,City), at(truck,City), dest(B,City), in(Q,truck), docked(truck) | - / 108 | - / 0 |
| logistics/deliver | at(truck,City), dest(B,City), docked(truck) | - / 18 | - / 0 |

- The state predicates differ from before in both Dungeon operators, CraftWorld pick and Logistics
  load. In MiniGrid reach they are the same, but no longer name the items. Logistics deliver only
  loses the box names in its actions.
- In the other 12 operators the predicates are the same. Where the start changed, P or Q is already
  fixed by the abstract state, or was already told apart, so abstract states and actions are the same.
- CraftWorld pick: 18 of 24,255 abstract states are unsafe, because `chopped(Tree)` without the
  tree's name does not say which of two trees is chopped.

**The a\* test on single predicates** ("can it go and leave one shared optimal action and value?"):

- After Refine with its removal of never-optimal actions, a predicate can go in 1 of the 18 operators:
  Dungeon get_key_in_door loses `holding(K)` and `holding(Q)` (5,356 to 4,754 abstract states).
- Taxi pickup before any action is removed: `at(Q,Location)` and `delivered(Q)` can go (1,856 to 232
  states). That is the result of removing the never-optimal actions.

Files: `lifted/` (one per operator), `stages_taxi.json`, `stages_boxworld.json`, and
`abstractions.json` in the form that `prompt_ablation` reads.
