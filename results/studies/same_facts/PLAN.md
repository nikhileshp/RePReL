# Rerun: the same facts and distances for the LLM, D2L and GRL

Written before any run. Nick, Dec 28: "distances should be used the same way as GRL"; if D2L and GRL
get neighboring cells, the LLM gets the same; both kinds of distance are run in full.

## What every method gets

| | Before | Now |
|---|---|---|
| Domain predicates | all three | all three |
| Neighbor cells by direction | D2L, GRL | all three |
| Row and column numbers | LLM; D2L and GRL through a counting feature (`r_til_c`) | nobody |
| 5x5 window around the agent | LLM | nobody |
| Distance | LLM (computed from coordinates) | all three, only `Dist[C1; step; C2]` |

`step(l, m)` is one relation between neighboring cells. It never crosses a wall.

- **through:** obstacles are ignored. GRL's definition: steps along the domain's own neighbor facts.
- **around:** l must be a cell that the agent can enter now, or its own. Only cells on the way have
  to be free, so gold inside a rock is reachable once a free cell next to it is.

Because "around" is one relation too, the distance from the agent to the operator's object has size 7
in both versions. D2L and GRL use every feature up to size 8 (GRL's paper: 5; 7 is the least that
allows the distance with our `at(P, c)`). Transitive closures stay out for every method.

MiniGrid's neighbor facts linked wall cells. They no longer do.

## How each method uses a distance

- **D2L:** zero or not, and whether an action lowers or raises it (as published).
- **GRL:** the number itself as a network input; no distance on the action side (as published).
- **LLM:** as D2L. The code gets `dist`, which says only zero, positive or infinite, and `change`,
  which says whether an action lowers or raises a distance. It cannot read the number or compare
  two distances.

## Runs

| Domain | Operators | Versions |
|---|---|---|
| MiniGrid, Dungeon World, CraftWorld, Gold Miner | 10 | 2 |
| Office, Taxi (walls are the only obstacles, so the versions are equal) | 4 | 1 |
| Box World | 2 | 2 |

- **LLM:** Haiku, 5 runs x 3 rounds of 4 candidates: 28 operator-versions x 15 = 420 calls (not 480,
  because Office and Taxi run once).
- **D2L and GRL:** selected and trained again for every operator-version. GRL: 5 seeds.
- **Not repeated:** No abstraction, PDDL with refinement and Expert-written use no distances.
  "PDDL with refinement" is repeated in MiniGrid only if the neighbor fix changes its states.
- The prompt says that test maps are larger, without sizes and without the advice on capped
  differences. The share of new abstract states on the largest training maps is shown as feedback
  (not in Dungeon World, Office, Taxi and Box World, which train on one map size). It is the same for both versions.

## Measures, fixed now

1. Zero-shot and few-shot (50,000 steps) success on the whole task, larger maps.
2. Share of training states without a shared optimal action, and number of abstract states.
3. Per method: around minus through, with a 95% interval from resampling runs or seeds within each
   domain. A version is called better for a method only if the interval excludes 0.

The LLM runs are scored under three picks, without new calls: the rule so far, the smallest share
of new abstract states, and the fewest abstract states. Which one the paper uses is Nick's decision.

**Main version for the paper: through**, because it is GRL's definition. This is fixed before the
results; "around" is reported next to it whatever comes out.

**Taxi and Box World** (`same_exact.py`, added before any of their runs). Exact training models, as
the LLM is scored on. Test sets: Taxi 5x5, 4x4 with 3 passengers, 6x6 open and 6x6 with walls; Box
World 8x8, 10x10 and 12x12 with 2 boxes, and 3, 4 and 5 boxes. 400 start states, the same for every
method. Among equal actions one is drawn at random before and after learning, as in the grid
domains. The older Taxi and Box World numbers took the first one after learning, so No abstraction,
PDDL with refinement and Expert-written must be scored again this way before they share a table with
the new runs. The gem is a predicate for D2L and GRL because the LLM is shown it.

## Change after the first LLM runs (December 28, evening)

307 of 1,560 LLM candidates crashed (MiniGrid 157 of 360, Box World 87 of 240), nearly all because
the prompt did not say that `change` and `dist` take only the given state and action. The prompt and
the error message now say it (f52d7148), and all 420 calls are made again in all seven domains. The
first runs stay in `proposals/` and `score/`; the new ones are in `proposals_v2/` and
`score_proposals_v2/` (`SAME_PROPOSALS=proposals_v2`). D2L and GRL are not run again. A run without a
working candidate for some operator counts as 0; before, it was left out.

## Known before the runs

- A hand-written rule on one distance (`studies/distances`) already reaches .88 and .92 (through) or
  1.00 and 1.00 (around) on the larger CraftWorld maps, zero-shot, and .06 and .01 or .04 and .01 in
  Gold Miner. So in CraftWorld distances give away most of the walking, and large gaps between methods can only
  come from tools, order and obstacles.
- D2L's feature generator at size 7 finds the distance to the operator's object and picks it first
  in CraftWorld go_to in both versions.
- All older LLM, D2L and GRL results in these domains used other facts. They are not mixed with the
  new ones in one table.

## Order

1. Shared facts (`reprel/rddl/same_facts.py`) with tests. 2. New prompt for each domain, checked for
coordinates. 3. One trial run per version on Gold Miner reach. 4. LLM, D2L and GRL runs.
5. Scoring.

## Checked before the runs

- The LLM's `dist` and `change` agree with D2L's `Dist[agent; step; target]` (DLPlan, size 7) in
  every compared state and action: 10,394 states, from Gold Miner get, reach and CraftWorld pick,
  go_to in both versions and Gold Miner mine in "around".
- The prompts of the five grid domains name no row, column, window or map size of a test.
- **Size limit 8 instead of 9, changed before the runs.** The feature generator stops at 20,000
  elements, and earlier runs with "size 9" were cut there without a message: their lists end at size
  6 (Office, Dungeon World attack_enemy), 7 (Gold Miner get and mine, Dungeon World
  get_key_in_door) or 8. Checked by raising the cap on Gold Miner get. The limit is now 2,000,000
  and an incomplete list is an error. Size 8 is complete in one to two minutes on 1,000 states;
  size 9 has several times as many features.
- Trial, one LLM run per version on Gold Miner reach: 24 candidates, no error, all use `dist` and
  `change`; no candidate is safe. No change to the prompt. A feature that names a cell is now an
  error (no trial candidate does).
- With the same single feature, the LLM's code and D2L's feature get the same score in every seed and
  test map of Gold Miner, in both versions.
