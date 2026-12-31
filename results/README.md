# Results

One folder per domain, plus `studies/` (questions asked across domains) and `archive/` (work the current experiments replaced). Files were moved here on December 23, 2026 without changing their contents, so text inside older files can still name the old folders. `python -m reprel.scripts.move_results` prints where an old path goes now.

## Domains

`taxi`, `boxworld`, `minigrid`, `dungeon`, `craftworld`, `office`, `goldminer`, `blocksworld`, `hanoi`, `logistics`, `miconic`

| Folder in a domain | What it holds |
|---|---|
| `summary/` | The tables to read first (Taxi and Box World): `zero_shot.csv`, `curves.csv` (few-shot), `whole_task.csv` |
| `proposals/` | Haiku's rounds: prompts, answers, scores. `run0` to `run4` are the five runs, `control/` the runs with disguised names |
| `abstractions/` | Features selected by D2L and other abstractions without an LLM |
| `learned_q/` | Q-values learned from sampled transitions, and how they compare with the exact ones |
| `runs/zero_shot/` | Success on larger problems without learning there |
| `runs/few_shot/` | Learning curves on larger problems (50,000 steps); `grl/` holds the GRL baseline |
| `runs/whole_task/` | The full task, all operators together |
| `runs/starts/` | The fixed start states of the tests |
| `models/` | Summaries of the exact models used for scoring; the models themselves are not in git |

A domain has only the folders it has results for.

## Which numbers are current

**See [STATUS.md](STATUS.md).** Every folder with old runs has a file `OLD.md` that says why. The commands below rebuild old tables:

| Result | Files | Rebuild |
|---|---|---|
| Taxi, all methods | `taxi/summary/` | `python -m reprel.rddl.taxi_export` (needs the models), `... whole-task`, `... reset` |
| Box World, all methods | `boxworld/summary/` | `python -m reprel.rddl.bw_export` (needs the models), `... reset` |
| Whole task: MiniGrid, Dungeon, CraftWorld, Office, Gold Miner | `<domain>/runs/whole_task/<domain>.json` | `GRID_SAMPLED=1 python -m reprel.rddl.grid_task eval <domain>`, then `grl <domain>` |
| Per operator: Gold Miner | `goldminer/runs/few_shot/` | `GRID_SAMPLED=1 python -m reprel.rddl.grid_run table` |
| Per operator: Blocksworld, Hanoi, Logistics | `studies/planning/few_shot_table.md` | `python -m reprel.rddl.planning_practice table` |
| Blocksworld, Hanoi, Logistics: Haiku's five runs | `studies/planning/haiku/table.md` | `python -m reprel.rddl.planning_haiku_table` |

One figure per domain from these files: `python -m reprel.scripts.plot_domains <folder>` (needs matplotlib).

**Exact Q\*, not learned:** `<domain>/runs/few_shot/exact_q/` holds the only per-operator numbers for MiniGrid, Dungeon, CraftWorld and Office. They were trained on every reachable state with exact values, not on sampled transitions. `studies/planning/zero_shot_table.md` and `summary/` for Taxi and Box World were also trained that way; `studies/sampled_q/` checks that the selected features there stay the same with sampled transitions.

## Studies

| Folder | Question |
|---|---|
| `selection/` | Which candidate should be selected, and what goes wrong with unsafe ones |
| `loop_ablation/` | Does feedback to the LLM help |
| `locality/` | How much of the map features should see |
| `sampled_q/` | Do the picks change when Q-values are learned from samples |
| `planning/`, `grid/` | Tables and proposer scripts shared by several domains |

## Archive

| Folder | What it was |
|---|---|
| `forge_dec14/` | December 14 experiments and later CraftWorld DQN runs (`EXPERIMENTS.md`) |
| `grid_python/` | The four grid domains on the original Python simulators; its proposals are still scored as a baseline |
| `exact_q/` | Whole-task and few-shot runs with exact Q-values, replaced by learned ones |
| `largo/`, `dynabs/` | Earlier methods |

## Files git does not hold

Models, learned Q-value tables of the grid domains and networks are too large and stay on the machine that made them. After pulling, run `python -m reprel.scripts.move_results --apply` there to move them to the new folders.
