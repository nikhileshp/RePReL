# GRL with the authors' code

GRL (Karia & Srivastava, IJCAI 2022) run with the authors' code on our domains, on the facts of
`same_facts` (the same as the LLM and D2L), in two ways: `operators` (one learner per operator, the
planner picks the operator) and `whole` (one learner on the whole task, no operators). Code:
`reprel/rddl/grl_authors.py`, `grl_authors_planar.py`; checks: `tests/test_grl_authors.py`.

    git clone -b ijcai-22 https://github.com/AAIR-lab/GHN && git -C GHN checkout 70d05c5c
    export GHN=$PWD/GHN
    PY=.venv-grl/bin/python JOBS=10 VERSIONS="through" bash results/studies/grl_authors/run_all.sh

`features/<version>/` holds the output of their `d2l_features.py` (size up to 5, their default; no
transitive closures, which the script drops). To make it again, build their generator (see their
README), set `GHN_FEATUREGEN` to its folder and run `python -m reprel.rddl.grl_authors features
DOMAIN VERSION OPERATOR` (`task` for the whole task).

| | theirs in the paper's domains | here |
|---|---|---|
| network, replay, training interval, epochs | 64x3, 20,000, 32, 25 | the same |
| learning rate, discount, episode length | .05/.9 or .3/1.0, 40 steps (no goals) | .8, 1.0, 250 steps, as in their goal-reaching configurations (Gripper, VisitAll) |
| training | 3 problems, small to large, 1,250 episodes each | the training layouts, small to large, in 3 parts, 1,250 episodes each |
| features | sampled from the first problem | sampled from the smallest layout that has every kind of object |
| reward | the domain's | ours: -0.1 per step, +11 at the end, -11 for a failure |

Every state comes from acting and resetting. In `runs/<version>/`, `training` is the greedy success
on the layouts of each part right after it, `network_on_training` the network alone (an empty
table) on all training layouts, `zero` and `few` the test sets as in `grid_task` and `same_exact`.

CHECKS.md: the setup on the four domains of their paper (it agrees with their Figure 3), and our
domains with 10 times as many training episodes (`GRL_LONG=10`).

`nets/<version>/` holds each run's networks (`grl_authors.load` reads them), so they can be scored
on other maps or trained longer. A run gives the same network every time; `nets` in place of `run`
trains it without the tests. `steps` is the number of environment steps of training, `steps_of` its
share per operator; each few-shot curve adds 50,000 steps on the test set.

`paper_domains/run.sh` runs the four domains of their paper with their configurations, 10 runs, with
random actions for comparison; `table.py` there makes the table.

Short tasks (`run_short.sh`, `table_short.py`): the same maps, but the whole task starts 2, 4, 8 or
16 steps from its end (`GRL_SHORT`), in training up to that many. Training stops after 50,000
steps per part instead of 1,250 episodes, because short episodes would give the network few updates.

`GRL_SETUP` picks the authors' pair of reward, discount and learning rate: `goal` (-1 per step,
nothing more at the end, -250 for a failure; 1.0, .8) or `positive` (our reward; .9, .05). The runs
without either name in their file used our reward with 1.0 and .8 and are out of date, as are their
CraftWorld training maps (30 of the 39). `GRL_STEPS=N`: exactly N training steps, over all operators
and a third per part.

`run_few.sh`: learning on the new test maps (`same_validate.TESTS`) for 1M steps from the saved
networks, scored at 11 checkpoints within 300 steps and within twice the plan's steps.
