# Audit of the `new_domains` baselines (Office World, Box World): read and diff only, no runs

Branch `origin/new_domains`, read in a detached worktree at `7e14b30` (not merged, not
checked out over `feature/data-driven-check`). Paper: Kokel et al., ICAPS 2021, Table 1 and
Section "Experiments" (text extracted with `pdftotext -layout` from
harshakokel.com/pdf/Kokel_ICAPS2021.pdf). Released code: github.com/harshakokel/RePReL, branch
`main` (raw files; no commit hash visible): `core/reprel_environment/box_world.py`,
`box_world_gym/__init__.py`, `box_world_gym/envs/{box_world_env.py,boxworld_gen.py}`.

## a. Results on the branch

Only the per-task summaries (`results/<domain>/*_summary.csv`) and PNG curves are committed.
They hold the mean and std over seeds, not the median or range. The per-seed outputs
(`output_dir: outputs`) are not committed and are not on this machine. **Median and range:
not available.** Steps to 90%: median over the seeds that reach 0.9 (`reprel/scripts/plot.py:117`).

Conditions: `flat` (no planner, one Q-table over the full ground state), `reprel_none`
(planner, one Q-table per operator over the full ground state; in Box World with `at`
excluded, i.e. sensors only, `abstraction: {name: none, exclude: [at]}`), `reprel_dfoci`
(planner + Table 1 statements).

Office World: commit `d56a3f5`, `results/office/office_<task>_summary.csv`. 5 seeds (0-4),
200,000 steps, exploration linear 0.75 -> 0.01 over 500 episodes, evaluation every 5,000
steps, 20 episodes at exploration 0.01, max 300 steps per episode.

| task | condition | final success, mean (std) | steps to 90%, median | seeds reaching 0.9 |
|---|---|---|---|---|
| deliver_mail | D-FOCI | 1.00 (0.00) | 30,011 | 5/5 |
| | reprel_none (full state) | 1.00 (0.00) | 160,018 | 5/5 |
| | flat | 0.12 (0.05) | - | 0/5 |
| deliver_coffee | D-FOCI | 1.00 (0.00) | 30,012 | 5/5 |
| | reprel_none | 1.00 (0.00) | 115,029 | 5/5 |
| | flat | 1.00 (0.00) | 125,006 | 5/5 |
| **deliver_both** (our loop's task) | D-FOCI | 1.00 (0.00) | 40,050 | 5/5 |
| | reprel_none | 0.64 (0.07) | 155,012 | 1/5 |
| | flat | 0.03 (0.04) | - | 0/5 |
| visit_abcd | D-FOCI | 1.00 (0.00) | 70,039 | 5/5 |
| | reprel_none | 0.58 (0.07) | - | 0/5 |
| | flat | 0.00 (0.00) | - | 0/5 |

Box World: commit `7e14b30`, `results/boxworld/boxworld_task<k>_summary.csv`. 5 seeds (0-4),
1,500,000 steps, exploration linear 0.75 -> 0.01 over 2,000 episodes, evaluation every 25,000
steps, 20 episodes at 0.01. 10 x 10 grid; Task 1 = one box, first key owned; Task 2 = one
box; Task 3 = two boxes; max steps 200 / 200 / 300.

| task | condition | final success, mean (std) | steps to 90%, median | seeds reaching 0.9 |
|---|---|---|---|---|
| 1 | D-FOCI | 1.00 (0.00) | 25,019 | 5/5 |
| | reprel_none (sensors) | 1.00 (0.00) | 100,082 | 5/5 |
| | flat | 0.25 (0.04) | - | 0/5 |
| 2 | D-FOCI | 0.87 (0.05) | 125,070 | 5/5 |
| | reprel_none | 0.83 (0.07) | 1,100,004 | 5/5 |
| | flat | 0.12 (0.07) | - | 0/5 |
| 3 (two boxes) | D-FOCI | 0.79 (0.06) | 475,119 | 5/5 |
| | reprel_none | 0.01 (0.02) | - | 0/5 |
| | flat | 0.07 (0.04) | - | 0/5 |

## b. Abstraction used, against Table 1 and the released code

Branch files: `reprel/dfoci/office.yaml`, `reprel/dfoci/boxworld.yaml` (byte-identical to
the copies on `feature/data-driven-check`). Notation: `at(agent,L)` = agent-at(L),
`with(X)` = with-agent(X). Kept literals below were computed by the branch's own
`DFOCISpec.relevant_literals` (unrolled; `move` is the action).

| operator | kept by the branch's D-FOCI |
|---|---|
| Office pickup(X) | at(agent,·), at(X,L), with(X), wall(L1,Dir), plant(L2) |
| Office deliver(X) | at(agent,·), with(X), office(L), delivered(X), wall(L1,Dir), plant(L2) |
| Box World pick_key(K) | agent-at(·), direction(K,Dir2), own(K), neighbor(Dir,C) |
| Box World unlock(L) | agent-at(·), direction(L,Dir2), open(L), neighbor(Dir,C) |

Table 1 as printed (relevant parts; superscript +1 = next state, Ro = operator reward):

- Office movement: {agent-at(L1), move(Dir)} -> agent-at(L2)'; {agent-at(L1), move(Dir)} -> R.
- Office pickup(X): {agent-at(L1), at(X,L), **with-agent(X)**} -> with-agent(X)'; with-agent(X) -> Ro.
- Office deliver(X): {agent-at(L1), with-agent(X), office(L), delivered(X)} -> delivered(X)'; delivered(X) -> Ro.
- Office relevant sets: pickup {agent-at(L1), at(X,L), with-agent(X), move(Dir)}; deliver {agent-at(L1), with-agent(X), office(L), move(Dir), delivered(X)}.
- Box World movement: {**neighbor(Dir,C)**, agent-at(**L2**), move(D)} -> agent-at(**L1**)'; {**neighbor(Dir,C)**, agent-at(L1), move(D)} -> R.
- Box World pick key(K): {agent-at(L1), direction(K,Dir2), own(K)} -> own(K)'; own(K) -> Ro.
- Box World unlock(L): {agent-at(L1), direction(L,Dir2), open(L)} -> open(L)'; open(L) -> Ro.
- Box World relevant sets: pick key {**neighbor(Dir,C)**, agent-at(L1), direction(K,Dir2), own(K), move(D)}; unlock {**neighbor(Dir,C)**, agent-at(L1), direction(L,Dir2), open(L), move(D)}.

Differences, your copy vs the PDF:

1. Office pickup: the PDF has with-agent(X) as a parent of with-agent(X)'; your copy omits it.
2. Box World movement: the PDF has neighbor(Dir,C) as a parent of both agent-at' and R; your copy omits it.
3. Box World movement transition: the PDF writes agent-at(L2) -> agent-at(L1)' (indices
   swapped relative to Office); your copy has L1 -> L2. Probably a typo in the paper.
4. Box World: the PDF's relevant-predicate column lists neighbor(Dir,C) for both operators,
   so neighbor is kept by the paper's table as well, not only by the released code.
5. Everything else in your copy matches (Office movement, deliver; Box World pick_key, unlock
   statements and their reward lines).

Table vs branch:

- Office: the branch adds wall(L1,Dir) as a parent of the movement transition and of R, and
  plant(L2) as a parent of R. Neither is in Table 1. So the branch keeps wall and plant atoms
  in both operators. The operators' own statements match the PDF, including with(X) in pickup.
- Box World: identical to the PDF, including neighbor in movement and reward and the L2/L1
  swap.
- The paper merges pickup and visit into one operator for Office (text, Section Q1). Not
  checked on the branch.

Table vs released code (`core/reprel_environment/box_world.py`):

- Box World kept set: `["neighbor", "agent-at", f"direction({k},", f"own({k})"]` (pick_key)
  and `... f"open({k})"` (unlock), matched by substring. This is the same set as the table's
  relevant column and as the branch. Every neighbor atom is kept (all 8 directions, any
  object). The sub-goal object is renamed X; other objects keep their names (the line that
  would rename them to Y is commented out).
- Substring renaming can also hit `key_1` inside `key_10`. This cannot occur with this
  repo's colour names.
- The released code has no Office abstraction (`core/reprel_environment/` holds only
  `box_world.py`), so the Office table cannot be checked against released code.

## c. Comparability with our loop runs

Our loop: `reprel/dynabs/office.py` (Office `deliver_both`, 300 steps; Box World
`BoxWorldDomain(size=6, goal_length=2, fixed_colours=True)`), Taxi's learner settings.
Records: `results/dynabs/exp1/office/runs`, `results/dynabs/exp1/boxworld/<rule>/runs`.

### Office

| item | same / different | details |
|---|---|---|
| environment code | same | `reprel/domains/office.py` vs branch `office/domain.py`: only the import path, plus our `static_predicates = {office, plant, wall}` class attribute (metadata, not dynamics). Layout and planning files identical apart from imports. |
| predicates | same | same file |
| operators / planner | same | `office_planning.py` identical apart from imports |
| termination | same | domain success; 300-step limit in both |
| reward | **different** | branch: environment reward (-1 per step, -10 invalid move or plant) with terminal +100 per subtask; ours: intrinsic subtask reward, step -0.1, terminal 11, and a step that breaks the operator's precondition ends the subtask as failed (branch has no such rule) |
| budget | **different** | branch 200,000 steps; ours 100,000 per round and 100,000 final |
| schedule | **different** | branch 0.75 -> 0.01 over 500 episodes; ours 0.75 -> 0.01 over 2,000 episodes in rounds, fitted (80% of episodes, e.g. 612 of 765) in the final training |
| evaluation | same | every 5,000 steps, 20 episodes, exploration 0.01 |
| seeds | **different** | branch 0-4 (5); ours 3000-3009 (10) |
| task | partly | branch runs 4 tasks; ours `deliver_both` only |

### Box World

| item | same / different | details |
|---|---|---|
| environment code | **different** | ours is the earlier port. `goal_length` counts locked boxes (branch: items incl. gem, boxes = goal_length - 1); ours adds `fixed_colours`; branch adds the `own_first_key` guard and recomputes max_steps on override |
| grid | **different** | ours 6 x 6; branch and released gym 10 x 10 interior |
| locks / keys / gem | same count as Task 3 | ours 2 locked boxes = branch Task 3; no distractors in either (released gym: `num_distractor: 0`) |
| max steps | **different** | ours 100 x 2 = 200; branch Task 3 and released `task3-v1` 300 |
| colours | **different** | ours fixed per episode (red, then green); branch, paper and released gym resample per episode (ours 18 names, released 19 ids 0-18; paper says 18) |
| positions | same | layout drawn every episode in all three |
| sensors | same | neighbor over 8 directions (n, ne, ..., nw) in ours, branch and released gym |
| predicates / operators | same | same predicate table and planner apart from imports |
| termination | same | success on gem; step limit |
| reward | **different** | branch: env reward step -0.1, bump -0.2, key +1, gem +1 (= released gym kwargs), terminal 1.0; ours intrinsic step -0.1, terminal 11, precondition-break failure |
| budget | **different** | branch 1,500,000 (as the paper); ours 100,000 per round and final |
| schedule | **different** | both 0.75 -> 0.01 over 2,000 episodes in rounds; ours fitted in the final training |
| evaluation | **different** interval | branch every 25,000 steps; ours every 5,000; both 20 episodes at 0.01 |
| seeds | **different** | 0-4 vs 3000-3009 |
| Tasks 1-3 | branch matches paper | paper: T1 one lock, key owned; T2 key on grid + one lock; T3 two locks. The released gym's ids are shifted: `task1-v1` has no lock (goal_length 1), `task2-v1` = paper T1 (`own_key: True`), `task5-v1` = paper T2, `task3-v1` = paper T3. The branch follows the paper's numbering with limits 200/200/300 |

## d. Gaps

No branch baseline is comparable with our loop runs: the reward, budget, schedule and seeds
differ in both domains, and in Box World the grid, step limit, colour rule and domain code
differ too. Proposed reruns (not started; waiting for the go-ahead):

1. Office, our setting (`deliver_both`, our learner, 100,000 steps, fitted schedule,
   evaluation every 5,000): D-FOCI (Table 1 spec as on the branch) and full ground state,
   seeds 3000-3009 = **20 runs**. Needs a new reference script for Office and Box World,
   since `dynabs_exp1_reference.py` refuses D-FOCI outside Taxi.
2. Box World, our setting (6 x 6, two locks, fixed colours): D-FOCI and full state, seeds
   3000-3009 = **20 runs**.
3. Optional: the paper's Box World Task 3 (10 x 10, 300 steps, resampled colours) needs
   the loop itself rerun on that setting. Resampled colours break the lifted names (README
   3e), so this is a design decision, not a rerun.
