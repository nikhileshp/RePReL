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
| learning rate, discount, episode length | .05/.9 or .3/1.0, 40 steps (no goals) | 250 steps; .8/1.0 or .05/.9, see `GRL_SETUP` |
| training | 3 problems, small to large, 1,250 episodes each | the training layouts, small to large, in 3 parts, 1,250 episodes each |
| features | sampled from the first problem | sampled from the smallest layout that has every kind of object |
| reward | the domain's | -1 per step (Office, onto a plant: -11), as in their goal-reaching tasks |

Every state comes from acting and resetting. In `runs/<version>/`, `training` is the greedy success
on the layouts of each part right after it, `network_on_training` the network alone (an empty
table) on all training layouts, `zero` and `few` the test sets as in `grid_task` and `same_exact`.

CHECKS.md: the setup on the four domains of their paper (it agrees with their Figure 3), and our
domains with 10 times as many training episodes (`GRL_LONG=10`).

`nets/<version>/` holds each run's networks (`grl_authors.load` reads them), so they can be scored
on other maps or trained longer. A run gives the same network every time; `validate` in place of
`run` scores it on the validation maps only. `steps` is the number of environment steps of training, `steps_of` its
share per operator; each few-shot curve adds 50,000 steps on the test set.

`paper_domains/run.sh` runs the four domains of their paper with their configurations, 10 runs, with
random actions for comparison; `table.py` there makes the table.

Short tasks (`run_short.sh`, `table_short.py`): the same maps, but the whole task starts 2, 4, 8 or
16 steps from its end (`GRL_SHORT`), in training up to that many. Training stops after 50,000
steps per part instead of 1,250 episodes, because short episodes would give the network few updates.

`GRL_SETUP` picks one of the authors' two settings, both with -1 per step and nothing more at the
goal: `g10` (discount 1.0, rate .8; their goal-reaching tasks) or `g09` (discount .9, rate .05; their
tasks in which an agent can be lost, such as Navigation). Their episodes end only at the goal or at
the step limit. So after a failure the agent stays where it is, can only wait, and pays 1 per step
until the episode's limit. On the new maps (`few`) these waiting steps change the table, but they are
not counted as learning steps and not replayed; in training they are ordinary steps.

`CHOICE.md` (`run_choice.sh`, `choice.py`): the setting and the feature size (4 to 7) of each domain
and learner, chosen by zero-shot success on the validation maps. The authors fix the size at 5 and
call it "a tunable hyperparameter". Few-shot has its own choice, by
the success after 50,000 steps of learning on the validation maps.

OLD, do not use: files with `_goal` in their name (size 5, a cost of 250 at a failure) and those without
a setting (our reward with 1.0 and .8; 30 of CraftWorld's 39 training maps); RESULT.md, ZERO.md,
SHORT.md and the figures are made from them. All Office files but the features use its old rules.
`GRL_STEPS=N`: exactly N training steps, over all operators
and a third per part.

`run_final.sh nets|zero|few` (`jobs.py`), after the choice: the networks of seeds 3 and 4, zero-shot
on the final test maps (`same_no_feedback.TESTS`; the main result), and learning there for 1M steps:
in the grid domains on 4 groups of 8 maps (8 of each of the 3 enemy layouts in the large room), group g
with the network of seed g; in Taxi and Box World
on one map at a time. `DRY=1` lists the jobs. `VERSION=around` before a script:
the same with distances around obstacles (CHOICE_around.md). Office and Taxi have one version, `through`.

## Few-shot curves to 1M steps, around (Jan 2, current)

Table: `FEW_around.md`. Figure: `python plot.py figures/few_1m`. Raw runs: `few/` on
claude/project-thread-87dwf6 at e52c83d1. Four groups of maps per size, network seed = group.

## Few-shot curves to 100k steps (Jan 1, OLD, replaced by the section above)

`few_100k/` holds one group of maps per size (seed 0; 8 maps, in Dungeon World's large room 24),
"around" (Office has one version of the facts), with the setting and size from `CHOICE_around.md`.
GRL goes on with its own Q-learning from its trained network; the success is the share of test starts
solved within the normal step limit. Two runs (CraftWorld, whole task, 10x10 and 12x12) come from the
PC, the others from a second machine, where four of the networks were trained again with seed 0.
Missing: CraftWorld whole task 14x14; Office per operator stops at 50k (out of memory).
The runs to 1M steps with four groups replace these. Figure:
`python plot.py figures/few_100k --folder few_100k --most 100000 --groups 1`
