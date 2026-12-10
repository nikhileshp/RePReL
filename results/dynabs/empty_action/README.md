# Empty start with action -> R, β over the restricted node set (`1g+action`): results

Run 2026-12-09. Settings and predictions: `plan/2026-12-09-empty-start-with-action.md`
(committed before the runs, 2173132). Commands: `results/dynabs/empty_action_jobs.txt`;
stdout: `results/dynabs/empty_action_stdout.txt`; per-run logs: `logs/`; records: `runs/`
(rows in `raw/`, not in git). 50 runs, exit 0 in all 50, no traceback in any log. Office runs
use fixed items (`random_items` false in all 10). No LLM call.

Condition `1g+action`: as `1g` (ties wait, no removal), but the DBN is built over
`restrict(nodes)`, the node set of the LLM (`1d`, `1b`) and PDDL (`1p`) starts (checked: same
Now and Next nodes in every operator of every setting), and starts from `action -> reward`,
`action -> terminated`.

## Result: identical to `1g`, run by run

Compared with the stored `1g` run of the same setting and seed
(`results/dynabs/exp1/warm_c/runs/1g_*`):

| Setting | Runs | Final φ_o same | Non-action edges same | Action edges at end | Rounds and steps to final abstraction same | Final success same | Whole final-training curve same | Median success (1g+action / 1g) | In-scope edges at end (1g+action / 1g) |
|---|---|---|---|---|---|---|---|---|---|
| Taxi, 1 passenger | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 1.00 / 1.00 | 17 / 13 |
| Taxi, 2 passengers | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 1.00 / 1.00 | 17 / 13 |
| Taxi, 3 passengers | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 1.00 / 1.00 | 17 / 13 |
| Office | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 0.00 / 0.00 | 10 / 6 |
| Box World | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 0.85 / 0.85 | 17.6 / 13.6 |

The two action edges per operator add 4 in-scope edges per setting and change nothing else.
Dropping the variables about other objects of a role's type changed nothing either, and could
not: the logged variables come from `NodeLifter` (`reprel/dynabs/rows.py`), which takes the
operator's role and global nodes only, in every condition. In `1g` those other-object nodes were
in the DBN's node set but never in the rows (they were in the hidden part there too; checked on
the stored random-Office rows: `1g` and `1d` log the same four `pickup` variables). The plan's
remark that the node set "decides the logged variables" was wrong.

## Predictions

- A-P1 (φ_o identical in ≥ 48/50): **held**, 50/50.
- A-P2 (non-action edges identical in ≥ 45/50; action edges kept 50/50): **held**, 50/50 and 50/50.
- A-P3 (final success equal in ≥ 45/50; medians equal): **held**, 50/50; whole curves equal 50/50.
- A-P4 (rounds and steps to the final abstraction equal in ≥ 45/50): **held**, 50/50.
- A-P5 (in-scope edges at end = 1g's + 2 per operator): **held**, 50/50.

## Reading

The empty start's smaller DBNs in the edge-count table and the viewer came from the missing
action edges and the larger node set, not from what refinement learns. The edge check groups
every comparison by the action and never tests an action edge, so the edge has no effect on the
check, the kept sets or the learner.

## Office with random items (10 runs, `results/dynabs/office_random/runs/1g+action_*`)

Predictions in the plan's addendum (5c1572d, before the runs). Commands:
`results/dynabs/office_random_action_jobs.txt`; stdout: `results/dynabs/office_random_action_stdout.txt`.
Exit 0 in 10/10; `random_items` true in 10/10.

| Seed | 3000 | 3001 | 3002 | 3003 | 3004 | 3005 | 3006 | 3007 | 3008 | 3009 |
|---|---|---|---|---|---|---|---|---|---|---|
| `at(X,Location) -> with(X)'` added | no | no | no | no | no | no | no | no | no | no |
| Final success (1g+action / 1g) | 0.00 / 0.00 | 0.00 / 0.00 | 0.10 / 0.10 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.05 / 0.05 |
| `pickup` pairs, last round: proven / hidden | 0 / 26,384 | 0 / 24,136 | 0 / 27,734 | 0 / 27,410 | 0 / 24,659 | 0 / 29,501 | 0 / 24,681 | 0 / 25,095 | 0 / 23,660 | 0 / 25,724 |

Identical to the stored `1g` run of the same seed in 10/10 (final φ_o, non-action edges, whole
final-training curve). `pickup` keeps only `at(agent,Location)` in every run; median success 0.00.

- User's prediction (recovers): **failed**.
- A-R1 (identical to `1g` in ≥ 9/10, no recovery): **held**, 10/10.

Every pair of `pickup` rows with different outcomes also differs in the other items' cells (the
hidden part), so none proves a single variable; the action edges and the restricted node set
change neither the rows nor the rule.
