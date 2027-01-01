| operator | equals the prompt | states, current | per target, with applicable actions | states, unsafe | merges | per target, reward and outcome only | states, unsafe |
|---|---|---|---|---|---|---|---|
| taxi/pickup | yes | 232 | + `wall(at(taxi,Location),Dir)` | 232, 0 | same | - `wall(Location,Dir)` | 64, 19 |
| taxi/drop | yes | 232 | + `wall(at(taxi,Location),Dir)` | 232, 0 | same | - `wall(Location,Dir)` | 64, 19 |
| boxworld/pick_key | yes | 4240 | + `eq(0,at(K,Location))` | 4240, 0 | same | + `eq(0,at(K,Location))` | 4240, 0 |
| boxworld/unlock | yes | 264 | + `at(Key,Location)`, `eq(0,at(L,Location))` | 264, 0 | same | + `at(Key,Location)`, `eq(0,at(L,Location))` | 264, 0 |
| minigrid/pickup | yes | 1396 | the same predicates | 1396, 0 | same | - `facing(Dir)`, `at(agent,Location)`, `at(X,Location)`, `at(Q,Location)`, `way` | 1, 1 |
| minigrid/unlock | yes | 1648 | the same predicates | 1648, 0 | same | - `facing(Dir)`, `at(agent,Location)`, `wall(Location)`, `at(Item,Location)`, `way` | 1, 1 |
| minigrid/reach | yes | 16944 | the same predicates | 16944, 0 | same | the same predicates | 16944, 0 |
| dungeon/attack_enemy | yes | 13981 | + `dead(Q)` | 13981, 0 | same | the same predicates | 13981, 0 |
| dungeon/get_key_in_door | yes | 5356 | + `dead(Enemy)` | 5356, 0 | same | - `holding(Q)` | 4754, 0 |
| office/pickup | yes | 1482 | the same predicates | 1482, 0 | same | the same predicates | 1482, 0 |
| office/deliver | yes | 996 | the same predicates | 996, 0 | same | the same predicates | 996, 0 |
| craftworld/pick | yes | 24255 | the same predicates | 24255, 18 | same | - `at(agent,Location)`, `holding(Sticks)`, `at(Sticks,Location)`, `holding(Axe)`, `at(Axe,Location)`, `chopped(Tree)`, `baked(Wheat)`, `at(P,Location)`, `at(Wheat,Location)`, `way` | 1, 1 |
| craftworld/go_to | yes | 784 | the same predicates | 784, 0 | same | the same predicates | 784, 0 |
| goldminer/get | yes | 5792 | the same predicates | 5792, 0 | same | the same predicates | 5792, 0 |
| goldminer/reach | yes | 238 | the same predicates | 238, 0 | same | the same predicates | 238, 0 |
| goldminer/mine | yes | 49024 | the same predicates | 49024, 216 | same | the same predicates | 49024, 216 |

## Where the prompt's state predicates come from

| operator | found by the whole-set test | added by the last step across maps | per target with pairs across maps, instead of the last step | states | merges |
|---|---|---|---|---|---|
| taxi/pickup | `at(P,Location)`, `at(taxi,Location)`, `wall(Location,Dir)` | none | as above |  |  |
| taxi/drop | `at(taxi,Location)`, `dest(P,Location)`, `wall(Location,Dir)` | none | as above |  |  |
| boxworld/pick_key | `at(K,Location)`, `at(agent,Location)`, `at(Lock,Location)` | none | as above |  |  |
| boxworld/unlock | `at(L,Location)`, `at(agent,Location)` | none | as above |  |  |
| minigrid/pickup | `facing(Dir)`, `at(agent,Location)` | `at(X,Location)`, `at(Q,Location)` | + `wall(Location)` | 1608 | per target is finer |
| minigrid/unlock | `facing(Dir)`, `at(agent,Location)` | `wall(Location)`, `at(Item,Location)` | the same predicates | 1648 | same |
| minigrid/reach | `open(door)`, `facing(Dir)`, `at(agent,Location)`, `at(Item,Location)` | `wall(Location)` | + `at(G,Location)` | 16944 | same |
| dungeon/attack_enemy | `at(agent,Location)`, `facing(agent,Dir)`, `hp(E,Level)`, `agitated(E)`, `hp(agent,Level)`, `hp(Q,Level)`, `agitated(Q)`, `at(Key,Location)` | `at(E,Location)`, `kind(E,Kind)`, `kind(Q,Kind)` | + `at(Q,Location)` | 13981 | same |
| dungeon/get_key_in_door | `at(agent,Location)`, `facing(agent,Dir)`, `hp(Enemy,Level)`, `agitated(Enemy)`, `hp(agent,Level)`, `holding(K)`, `at(Q,Location)`, `holding(Q)` | `at(K,Location)`, `at(Enemy,Location)`, `kind(Enemy,Kind)` | - `holding(K)` | 5356 | same |
| office/pickup | `at(agent,Location)` | `at(Q,Location)` | + `at(X,Location)`, `plant(Location)`, `wall(Location,Dir)`; - `at(Q,Location)` | 1482 | same |
| office/deliver | `at(agent,Location)` | `at(Q,Location)` | + `office(Location)`, `plant(Location)`, `wall(Location,Dir)`; - `at(Q,Location)` | 498 | current is finer |
| craftworld/pick | `at(agent,Location)`, `holding(Sticks)`, `at(Sticks,Location)`, `holding(Axe)`, `at(Axe,Location)`, `chopped(Tree)`, `baked(Wheat)` | `at(P,Location)`, `at(Wheat,Location)` | + `at(Tree,Location)` | 24255 | same |
| craftworld/go_to | `at(agent,Location)` | `at(P,Location)`, `at(Wheat,Location)` | + `at(Axe,Location)`, `at(Tree,Location)`; - `at(Wheat,Location)` | 806 | per target is finer |
| goldminer/get | `at(agent,Location)`, `soft_rock(Location)`, `at(Q,Location)`, `hard_rock(Location)`, `holding(Q)` | `at(X,Location)` | the same predicates | 5792 | same |
| goldminer/reach | `at(agent,Location)`, `soft_rock(Location)`, `hard_rock(Location)` | none | + `at(G,Location)` | 238 | same |
| goldminer/mine | `at(agent,Location)`, `soft_rock(Location)`, `at(Tool,Location)`, `hard_rock(Location)`, `holding(Tool)` | `at(G,Location)` | the same predicates | 49024 | same |

## Edges of the per-target test, with applicable actions

**taxi/pickup**

- reward: `name`, `role(0)`, `rel(0,NBR,at(taxi,Location))`, `at(P,Location)`, `at(taxi,Location)`
- outcome: `name`, `role(0)`, `rel(0,NBR,at(taxi,Location))`, `at(P,Location)`, `at(taxi,Location)`
- at(taxi,Location)': `name`, `role(0)`, `rel(0,NBR,at(taxi,Location))`, `at(taxi,Location)`
- at(P,Location)': `name`, `role(0)`, `rel(0,NBR,at(taxi,Location))`, `at(P,Location)`
- applicable actions: `wall(at(taxi,Location),Dir)`
- wall(at(taxi,Location),Dir)': `name`, `role(0)`, `rel(0,NBR,at(taxi,Location))`, `at(taxi,Location)`, `wall(Location,Dir)`
- wall(Location,Dir)': `name`, `role(0)`, `rel(0,NBR,at(taxi,Location))`, `wall(Location,Dir)`

**taxi/drop**

- reward: `name`, `role(0)`, `rel(0,NBR,at(taxi,Location))`, `at(taxi,Location)`, `dest(P,Location)`
- outcome: `name`, `role(0)`, `rel(0,NBR,at(taxi,Location))`, `at(taxi,Location)`, `dest(P,Location)`
- at(taxi,Location)': `name`, `role(0)`, `rel(0,NBR,at(taxi,Location))`, `at(taxi,Location)`
- dest(P,Location)': `name`, `role(0)`, `rel(0,NBR,at(taxi,Location))`, `dest(P,Location)`
- applicable actions: `wall(at(taxi,Location),Dir)`
- wall(at(taxi,Location),Dir)': `name`, `role(0)`, `rel(0,NBR,at(taxi,Location))`, `at(taxi,Location)`, `wall(Location,Dir)`
- wall(Location,Dir)': `name`, `role(0)`, `rel(0,NBR,at(taxi,Location))`, `wall(Location,Dir)`

**boxworld/pick_key**

- reward: `name`, `role(0)`, `rel(0,NBR,at(agent,Location))`, `eq(0,at(K,Location))`, `at(agent,Location)`, `at(Lock,Location)`
- outcome: `name`, `role(0)`, `rel(0,NBR,at(agent,Location))`, `eq(0,at(K,Location))`
- at(agent,Location)': `name`, `role(0)`, `rel(0,NBR,at(agent,Location))`, `eq(0,at(K,Location))`, `at(agent,Location)`, `at(Lock,Location)`
- at(Lock,Location)': `name`, `role(0)`, `rel(0,NBR,at(agent,Location))`, `eq(0,at(K,Location))`, `at(Lock,Location)`
- at(K,Location)': `name`, `role(0)`, `rel(0,NBR,at(agent,Location))`, `eq(0,at(K,Location))`, `at(K,Location)`
- applicable actions: `at(K,Location)`, `at(agent,Location)`

**boxworld/unlock**

- reward: `name`, `role(0)`, `rel(0,NBR,at(agent,Location))`, `eq(0,at(L,Location))`, `at(L,Location)`, `at(agent,Location)`
- outcome: `name`, `role(0)`, `rel(0,NBR,at(agent,Location))`, `eq(0,at(L,Location))`
- at(agent,Location)': `name`, `role(0)`, `rel(0,NBR,at(agent,Location))`, `eq(0,at(L,Location))`, `at(agent,Location)`, `at(Key,Location)`
- at(L,Location)': `name`, `role(0)`, `rel(0,NBR,at(agent,Location))`, `eq(0,at(L,Location))`, `at(L,Location)`
- at(Key,Location)': `name`, `role(0)`, `rel(0,NBR,at(agent,Location))`, `eq(0,at(L,Location))`, `at(Key,Location)`
- applicable actions: `at(agent,Location)`, `at(Key,Location)`

**minigrid/pickup**

- reward: `name`, `object`, `way`
- outcome: `name`, `object`, `way`
- applicable actions: `facing(Dir)`, `at(agent,Location)`
- facing(Dir)': `name`, `object`, `way`, `facing(Dir)`
- at(agent,Location)': `name`, `object`, `way`, `at(agent,Location)`, `facing(Dir)`

**minigrid/unlock**

- reward: `name`, `object`, `way`
- outcome: `name`, `object`, `way`
- applicable actions: `facing(Dir)`, `at(agent,Location)`
- facing(Dir)': `name`, `object`, `way`, `facing(Dir)`
- at(agent,Location)': `name`, `object`, `way`, `facing(Dir)`, `at(agent,Location)`

**minigrid/reach**

- reward: `name`, `object`, `at(agent,Location)`, `facing(Dir)`
- outcome: `name`, `object`, `at(agent,Location)`, `facing(Dir)`
- at(agent,Location)': `name`, `object`, `at(agent,Location)`, `facing(Dir)`
- facing(Dir)': `name`, `object`, `way`, `facing(Dir)`
- applicable actions: `facing(Dir)`, `at(agent,Location)`, `at(Item,Location)`, `open(door)`
- at(Item,Location)': `name`, `object`, `at(Item,Location)`, `facing(Dir)`, `at(agent,Location)`
- open(door)': `name`, `object`, `open(door)`

**dungeon/attack_enemy**

- reward: `name`, `object`, `way`, `agitated(E)`, `hp(agent,Level)`, `hp(E,Level)`, `agitated(Q)`, `hp(Q,Level)`, `facing(agent,Dir)`, `at(Key,Location)`
- outcome: `name`, `object`, `way`, `agitated(E)`, `hp(agent,Level)`, `hp(E,Level)`, `agitated(Q)`, `hp(Q,Level)`, `facing(agent,Dir)`, `at(Key,Location)`
- at(Key,Location)': `name`, `object`, `way`, `hp(Q,Level)`, `at(Key,Location)`
- facing(agent,Dir)': `name`, `object`, `way`, `facing(agent,Dir)`
- hp(agent,Level)': `name`, `object`, `way`, `hp(agent,Level)`, `agitated(E)`, `agitated(Q)`, `hp(Q,Level)`, `facing(agent,Dir)`, `at(Key,Location)`
- hp(E,Level)': `name`, `object`, `way`, `hp(E,Level)`
- agitated(E)': `name`, `object`, `way`, `agitated(E)`
- hp(Q,Level)': `name`, `object`, `way`, `hp(Q,Level)`
- agitated(Q)': `name`, `object`, `way`, `hp(Q,Level)`, `agitated(Q)`
- applicable actions: `facing(agent,Dir)`, `at(agent,Location)`, `dead(Q)`, `at(Key,Location)`
- at(agent,Location)': `name`, `object`, `way`, `at(agent,Location)`, `dead(Q)`, `at(Key,Location)`
- dead(Q)': `name`, `object`, `way`, `hp(Q,Level)`

**dungeon/get_key_in_door**

- reward: `name`, `object`, `agitated(Enemy)`, `hp(agent,Level)`, `way`, `hp(Enemy,Level)`, `facing(agent,Dir)`, `holding(K)`
- outcome: `name`, `object`, `agitated(Enemy)`, `hp(agent,Level)`, `way`, `hp(Enemy,Level)`, `facing(agent,Dir)`, `holding(K)`
- facing(agent,Dir)': `name`, `object`, `way`, `facing(agent,Dir)`
- hp(agent,Level)': `name`, `object`, `hp(agent,Level)`, `agitated(Enemy)`, `way`, `hp(Enemy,Level)`, `facing(agent,Dir)`, `holding(K)`
- hp(Enemy,Level)': `name`, `object`, `hp(Enemy,Level)`
- agitated(Enemy)': `name`, `object`, `agitated(Enemy)`, `hp(Enemy,Level)`
- holding(K)': `name`, `object`, `holding(K)`
- applicable actions: `at(agent,Location)`, `facing(agent,Dir)`, `holding(K)`, `dead(Enemy)`, `at(Q,Location)`, `holding(Q)`
- at(agent,Location)': `name`, `object`, `way`, `at(agent,Location)`, `holding(K)`, `dead(Enemy)`, `at(Q,Location)`
- dead(Enemy)': `name`, `object`, `hp(Enemy,Level)`
- at(Q,Location)': `name`, `object`, `hp(Enemy,Level)`, `at(Q,Location)`
- holding(Q)': `name`, `object`, `holding(Q)`

**office/pickup**

- reward: `name`, `object`, `at(agent,Location)`, `way`
- outcome: `name`, `object`, `at(agent,Location)`, `way`
- at(agent,Location)': `name`, `object`, `at(agent,Location)`, `way`
- applicable actions: `at(agent,Location)`

**office/deliver**

- reward: `name`, `object`, `at(agent,Location)`, `way`
- outcome: `name`, `object`, `at(agent,Location)`, `way`
- at(agent,Location)': `name`, `object`, `at(agent,Location)`, `way`
- applicable actions: `at(agent,Location)`

**craftworld/pick**

- reward: `name`, `object`
- outcome: `name`, `object`
- at(agent,Location)': `name`, `object`, `way`, `at(agent,Location)`
- at(Axe,Location)': `name`, `object`, `at(Axe,Location)`, `holding(Axe)`, `way`
- holding(Axe)': `name`, `object`, `holding(Axe)`, `at(agent,Location)`, `at(Axe,Location)`
- at(Sticks,Location)': `name`, `object`, `at(Sticks,Location)`, `holding(Sticks)`, `way`
- holding(Sticks)': `name`, `object`, `holding(Sticks)`, `at(agent,Location)`, `at(Axe,Location)`
- applicable actions: `chopped(Tree)`, `at(agent,Location)`, `at(Axe,Location)`, `holding(Axe)`, `at(Sticks,Location)`, `holding(Sticks)`, `baked(Wheat)` (3338 transitions unexplained)
- chopped(Tree)': `name`, `object`, `chopped(Tree)`, `way`, `holding(Axe)`, `baked(Wheat)`, `at(Axe,Location)` (66 transitions unexplained)
- baked(Wheat)': `name`, `object`, `baked(Wheat)`, `way`, `holding(Axe)`, `at(Axe,Location)`

**craftworld/go_to**

- reward: `name`, `object`, `way`, `at(agent,Location)`
- outcome: `name`, `object`, `way`, `at(agent,Location)`
- at(agent,Location)': `name`, `object`, `way`, `at(agent,Location)`
- applicable actions: `at(agent,Location)`

**goldminer/get**

- reward: `name`, `object`, `way`
- outcome: `name`, `object`, `way`
- applicable actions: `at(agent,Location)`, `soft_rock(Location)`, `at(Q,Location)`, `hard_rock(Location)`, `holding(Q)`
- at(agent,Location)': `name`, `object`, `way`, `at(agent,Location)`
- soft_rock(Location)': `name`, `object`, `way`, `soft_rock(Location)`, `at(agent,Location)`
- at(Q,Location)': `name`, `object`, `way`, `at(Q,Location)`, `at(agent,Location)`
- hard_rock(Location)': `name`, `object`, `way`, `hard_rock(Location)`
- holding(Q)': `name`, `object`, `way`, `holding(Q)`

**goldminer/reach**

- reward: `name`, `object`, `way`
- outcome: `name`, `object`, `way`
- applicable actions: `at(agent,Location)`, `soft_rock(Location)`, `hard_rock(Location)`
- at(agent,Location)': `name`, `object`, `way`, `at(agent,Location)`
- soft_rock(Location)': `name`, `object`, `way`, `soft_rock(Location)`, `at(agent,Location)`
- hard_rock(Location)': `name`, `object`, `way`, `hard_rock(Location)`, `at(agent,Location)`

**goldminer/mine**

- reward: `name`, `object`, `way`, `at(agent,Location)`
- outcome: `name`, `object`, `way`, `at(agent,Location)`
- at(agent,Location)': `name`, `object`, `way`, `at(agent,Location)`
- applicable actions: `at(agent,Location)`, `holding(Tool)`, `hard_rock(Location)`, `soft_rock(Location)`, `at(Tool,Location)`
- holding(Tool)': `name`, `object`, `way`, `holding(Tool)`, `at(agent,Location)`, `at(Tool,Location)` (506 transitions unexplained)
- hard_rock(Location)': `name`, `object`, `way`, `hard_rock(Location)`, `at(agent,Location)`
- soft_rock(Location)': `name`, `object`, `way`, `soft_rock(Location)`, `at(agent,Location)`
- at(Tool,Location)': `name`, `object`, `way`, `at(Tool,Location)`, `at(agent,Location)` (506 transitions unexplained)
