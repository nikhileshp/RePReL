# Issues found while running the data-driven experiments

Issues in code that this programme does not change. Recorded here; not fixed.

## 1. The executor can start `pickup(P)` for a passenger that is already delivered

**Status:** open. Found in E1 (all-rows table, 3 passengers), counted in E1b part d. The
executor was not changed and the existing training was not run to confirm it; the statement
about the existing training comes from reading the code.

**What the executor does.** `RePReLExecutor.run_episode` in `reprel/execution/executor.py`
(the same file on `dynamic_abstraction`, commit `8e8587b`, and on this branch; their diff is
empty):

- line 99: the plan is made once, at the start of the episode;
- lines 104 to 108: the planned operators are taken in order, and one is skipped only when
  its termination condition already holds (`op.is_terminated(state, ...)`, line 106). The
  precondition is not tested before an operator starts;
- lines 168 to 175: the plan is made again only after a failed subtask (`out.failed`, which
  needs `fail_on_precondition_break`) or after `max_operator_steps`.

The termination of `pickup(P)` is "P is in the taxi" (`reprel/domains/taxi_planning.py`, line
30). For a delivered passenger that is false, so `pickup(P)` is not skipped. It then cannot
complete: a delivered passenger cannot board. With no step limit per operator it runs until
the episode's step limit.

**How a passenger gets delivered before its `pickup` starts.** The primitive action `pickup`
boards whichever waiting passenger is on the taxi's cell. While `pickup(p1)` runs, the agent
can board p2 instead; with failure termination off the subtask goes on, and the agent can
drive p2 to its destination and drop it. Later the plan reaches `pickup(p2)`.

**Settings where it can happen** (from the code):

- `executor.fail_on_precondition_break: false`, the default (`executor.py`, line 42), and
- `executor.max_operator_steps: null`, the default (line 31) and the value in
  `reprel/configs/taxi_reprel_dfoci.yaml`, `taxi_reprel_none.yaml` and `taxi_flat.yaml`
  (line 8 of each), and
- three or more passengers. With two, the episode ends when the second passenger is
  delivered, before such a call can start.

With `fail_on_precondition_break: true` (as in `reprel/configs/taxi_verify.yaml`) boarding
the wrong passenger ends the subtask and the plan is made again, and the planner does not
plan a pickup for a delivered passenger.

**Counts** (E1b part d, `e1b/part_d.md`; training runs of 1,000,000 steps with the
hand-written abstraction, intrinsic reward, distinct depots, 10 seeds; a call is a run of
consecutive steps of one operator instance inside one episode):

| passengers | failure termination | runs with such a call | calls per run | rows per run | share of all `pickup` rows | longest call |
|---|---|---|---|---|---|---|
| 2 | on | 0/10 | 0 | 0 | 0 | |
| 2 | off | 0/10 | 0 | 0 | 0 | |
| 3 | on | 0/10 | 0 | 0 | 0 | |
| 3 | off | 10/10 | 5.7 [4.3, 7.1] (1-10) | 3,090 [2,318, 3,950] (941-5,743) | 0.66% (0.21-1.23) | 950 rows |

5.4 of the 5.7 calls per run are in the first third of training. Every call that started with
its precondition false was such a call, and the reverse.

**What was not checked.** The environment reward (the default of the existing training);
four or more passengers; whether the same happens for `drop`; how much return or how many
steps it costs the existing training.
