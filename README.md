# RePReL

A modular re-implementation of **RePReL** (Kokel et al., ICAPS 2021: *RePReL: Integrating
Relational Planning and Reinforcement Learning for Effective Abstraction*): a relational HTN
planner on top, per-operator reinforcement learners below, and D-FOCI statements that derive
safe, task-specific state abstractions.

Status: under construction. See `plan/` for the design specification and milestone plans.

Running experiments, where results and logs go, and where every figure is: [EXPERIMENTS.md](EXPERIMENTS.md).

## Layout (branch `largo-cmi`)

```
reprel/
  core/         atoms, immutable relational State, Domain interface + registry
  domains/      Taxi (+ Fickle), Office, Box World, toy Switches/Grabber, and their HTN models
  planning/     OperatorSpec / OperatorInstance, Planner interface, GTPyhop HTN wrapper
  abstraction/  Abstraction interface: none, dfoci, kept nodes; node sets and two-slice DBNs
  dfoci/        hand-written D-FOCI statements per domain (YAML)
  agents/       tabular Q-learning, epsilon schedules, per-operator AgentPool
  execution/    RePReLExecutor, FlatExecutor, option baselines, train()
  logging/      transition logs, metrics CSV, run log
  problems.py   each domain set up for learning (simulator, planner, learner values)
  llm_start/    starting DBNs from an LLM or from PDDL (prompts in reprel/llm_start/generate/prompts)
  rddl/         the RDDL domains and every method compared on them (current experiments)
  largo/        relational CMI refinement (new; see PLAN.md)
  legacy/       the old refinement, frozen, for the equivalence check only
reprel/llm_start/generate/       LLM prompts and hand DBNs
results/        one folder per domain, see results/README.md
results/archive/dynabs/exp1/   generated LLM starting DBNs and their transcripts (replayable)
```

## Setup

```bash
uv sync --extra dev
uv run pytest
uv run ruff check . && uv run mypy reprel tests
```

## Play a domain by hand

```bash
uv sync --extra dev --extra minigrid
uv run python -m reprel.scripts.play minigrid                  # UnlockPickup, in a window
uv run python -m reprel.scripts.play minigrid --task key_corridor --distractors 4 --seed 3
uv run python -m reprel.scripts.play minigrid --task door_key --size 16 --distractors 3
uv run python -m reprel.scripts.play dungeon                   # window; --text for terminal
uv run python -m reprel.scripts.play dungeon --dragons 2 --skeletons 1 --wraiths 1 --layout large
uv run python -m reprel.scripts.play boxworld                  # other domains: terminal
```

MiniGrid opens a window with MiniGrid's graphics on the left and, on the right, the HTN
plan, the ground atoms (just added in green, removed in red) and the static atoms. Keys:
arrows turn and move, Tab pick up, Shift drop, Space toggle, Backspace restart, N new
episode, Esc quit. `--text` plays MiniGrid in the terminal instead. MiniGrid is used fully
observed: atoms come from the whole grid, not
the 7x7 egocentric view (see `reprel/domains/minigrid_domain.py`).

In a window instead of the terminal (pygame; Dungeon is drawn with MaRePReL's sprites, other
domains show their text map; atoms and plan on the right, Z undoes a step):

```bash
uv sync --extra dev --extra gui
uv run python -m reprel.scripts.play_window dungeon
uv run python -m reprel.scripts.play_window dungeon --dragons 2 --wraiths 1 --layout large
```

Dungeon (single-agent port of MaRePReL's Dungeon, `reprel/domains/dungeon.py`): kill every
enemy, pick up the key it drops and put all keys in the door. Keys: `w`/`a`/`s`/`d` move (or
turn, when blocked), `f` attack, `g` defend, `e` pick up, `u` unlock (all act on the faced
cell). A line of keys plays in order, e.g. `fgfgf`. An enemy you hit strikes back on the next
step if you are next to it, unless you defend in that step. Map: `^v<>` agent, `d s w` enemies
(capital = about to strike), `k` key, `O` pillar, `D` door.

## Policy replay

`reprel/viz` learns the saved zero-shot and few-shot policies again (the results keep only their
success), compares each with the saved numbers and records episodes for a web page that shows the
board, the original and the abstract state and actions, the Q-values and the operator.

```
export PYTHONHASHSEED=0 GRID_SAMPLED=1 POLICY_REPLAY=<folder>
python -m reprel.viz.grid minigrid            # also dungeon, office, craftworld, goldminer
python -m reprel.viz.exact boxworld new6      # or taxi five_2p; one test set at a time
python -m reprel.viz.exact_grl boxworld       # GRL on the whole task; also taxi
python -m reprel.viz.planning hanoi move_disk # one operator; add "4 grl" for GRL
python -m reprel.viz.pack <page folder>       # the page; serve it with python -m http.server
```

## Quick look

```python
import numpy as np
from reprel.core import make_domain
import reprel.domains  # registers domains

dom = make_domain("taxi", num_passengers=2)
rng = np.random.default_rng(0)
state = dom.reset(rng)
print(state.to_strings())
t = dom.step(state, "north", rng)
print(t.reward, t.done)

from reprel.domains.taxi_planning import make_taxi_planner
plan = make_taxi_planner().plan(state, dom.goal(state))
print([str(op) for op in plan])  # ['pickup(p1)', 'drop(p1)', 'pickup(p2)', 'drop(p2)']

from reprel.abstraction import make_abstraction
abstraction = make_abstraction("dfoci", spec="taxi", signature=dom.predicates)
key = abstraction.abstract(state, plan[0])   # lifted relevant atoms for pickup(p1)
print(sorted(str(a) for a in key if a.pred != "wall"))  # ['at(?P,l_0_0)', 'at(taxi,l_6_3)']

from reprel.agents import AgentPool, LinearSchedule, QLearningAgent
from reprel.execution import RePReLExecutor, train
executor = RePReLExecutor(
    dom, make_taxi_planner(terminal_reward=10.0), abstraction,
    AgentPool(lambda: QLearningAgent(dom.n_actions, alpha=0.1, gamma=0.99)),
)
history = train(executor, rng, total_steps=100_000, eval_every=25_000, eval_episodes=20,
                eval_epsilon=0.01, schedule=LinearSchedule(0.75, 0.01, 2000))
print([(p.env_steps, p.eval.success_rate) for p in history])
```
