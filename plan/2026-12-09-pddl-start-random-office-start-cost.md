# PDDL start, Office with random items, cost of each start (plan; settings and predictions before any run)

Written 2026-12-09, before any run below. Three experiments; results in new folders, every log kept:
`results/dynabs/pddl_start/`, `results/dynabs/office_random/`, `results/dynabs/start_cost/`.

Protocol of every run = Table 2 (plan R7, `results/dynabs/exp1/warm_c_jobs.txt`): rounds of
100,000 steps, final training 100,000 steps with the domain's schedule (`--final-schedule
domain`), warm start C (`--warm-start offline`: each round after the first and the final training
start from every recorded step), evaluation every 5,000 steps, 20 episodes; seeds 3000-3009;
Box World also `--tie-break coarsest --patience 3 --round-limit 10`. Box World variant fixed6
(default), as the stored runs.

## E-P. PDDL start (condition `1p`)

Start: per operator, from the planner's definition (`reprel/domains/*_planning.py`), no LLM
call (`reprel/dynabs/pddl_start.py`): targets = effect atoms (add and delete) at t+1; parents of
each = every precondition atom (positive or negative) and the action; R_o and beta_o depend on
the effect atoms at t+1. The code's DBNs have current-step parents only, so R_o and beta_o get
the effect atoms' parents (the union, i.e. every precondition atom and the action). This is the
reading Table 1 already uses for D-FOCI's next-step R_o parents (`--rule function`). Atoms are
matched to the operator's nodes in scope (as the LLM starts; `restrict`); free variables of the
definition keep one type throughout (Box World `K2` is a key). Office `deliver`'s `with(office)`
is about another item, out of scope, and is dropped. The DBNs are printed in
`results/dynabs/pddl_start/starts.md` (written before any run).

Refinement: full, with removal (as 1d). Settings: Taxi 1, 2, 3 passengers, Office, Box World; 10
seeds each = 50 runs.

Report: median final success (last evaluation of the final training); final DBN against D-FOCI
with Table 1's metrics (`scripts/dynabs_dfoci_recall.py --rule function --agent-position --runs
results/dynabs/pddl_start --condition 1p`); rounds and environment steps until the abstraction
stops changing (definition below).

Predictions:
1. Taxi: final kept sets equal to 1d's (`warm_c`) in at least 9 of 10 runs per setting; success
   1.0 median; 2 rounds (3 in at most 2 of 10 runs with 3 passengers).
2. Office: success 1.0 in 10/10 runs: the start already has `at(X,L) -> with(X)'`, and removal
   keeps it as it does in 1d (paper, Q3).
3. Box World: the start keeps no agent position; refinement adds `at(agent,L)` in round 0 in
   10/10 runs. Median final success within 0.10 of LARGO's 0.85.
4. Recall (Table 1, with R_o, beta_o): Taxi and Office equal to 1d's median; Box World within one
   edge of 1d's median.

## E-R. Office with random item locations

Option `OfficeConfig.random_items` (env `DYNABS_OFFICE=random_items`, recorded in the run's
`domain_config`): every episode, the items a, b, c, d, mail and coffee (both coffee cells) are
put on distinct cells drawn uniformly from the cells that are neither a plant nor the office;
then the agent's start from the remaining free cells. The office stays at its layout cell:
`office(L)` is a static predicate and `deliver`'s precondition. Conditions: empty start (1g) and
LARGO (1d, LLM start: the stored Llama generations `llm/llama3.3-70b-rewardparent`, generation =
seed mod 3), 10 seeds each = 20 runs.

Report: whether `at(X,L) -> with(X)'` (pickup) is added, in how many runs and in which round;
environment steps until the final abstraction; median final success.

Predictions:
1. Empty start: the edge is added in 10/10 runs, in round 0 (items now move between episodes,
   so pairs of states that differ in `at(X,L)` alone exist).
2. LARGO: the edge is in every start's pickup proposal (paper, Q3) and stays in 10/10 runs.
3. Final success: median at least 0.8 in both; the pickup abstraction is larger than with fixed
   items (agent cell x item cell), so the 100,000-step final training may not finish.

## E-C. Cost of each start

For empty (1g), LLM (1d) and PDDL (1p) starts, in Taxi 1-3 p., Office and Box World; also Office
with random items (1g, 1d). Stored runs answer the 1g and 1d cells (`results/dynabs/exp1/warm_c`,
same protocol); nothing is re-run for them.

Definitions (per run). A_r = the abstraction (kept set per operator) round r trains on; A_n =
the final one. m = the first round with A_m = A_{m+1} = ... = A_n. Steps until the abstraction
last changes = environment steps of rounds 0..m-1 (0 if the start is final). Steps to success
>= 0.9 = environment steps, counting every round and the final training in order, at the first
evaluation with success >= 0.9 (none: reported as "not reached"). Report median and range.

Predictions:
1. Taxi: PDDL and LLM need the same steps until the last change as empty (100,000: one round of
   change) in at least 9/10 runs per setting.
2. Office (fixed items): empty never reaches 0.9; LLM and PDDL first reach it in the second
   round (between 100,000 and 200,000 steps).
3. Box World: PDDL needs no more steps until the last change than empty (median).
