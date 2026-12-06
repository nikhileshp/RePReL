# The new conflict labels on the stored learner logs, node variables only

Git hash `5af72ef`; `PYTHONHASHSEED=0 uv run python scripts/dynabs_hidden_rows.py --logs 3:1000 3:1001 3:1002 --labels-only`. Domain type: deterministic.

Settings: support two, a check every 1,000 steps, waiting on ties, no removal, no edge check; start: taxi cell, passenger cell, passenger in taxi. The only change from the gate is that the two rows of a conflict are compared over the full ground state.

## The runs are the stored ones

| log | rows now / stored | same step, action, trajectory row by row | distinct out-of-scope parts |
|---|---|---|---|
| b_3_true_1000 | 413472 / 413472 | {'step': True, 'action': True, 'trajectory': True} | 112 |
| b_3_true_1001 | 414409 / 414409 | {'step': True, 'action': True, 'trajectory': True} | 112 |
| b_3_true_1002 | 412756 / 412756 | {'step': True, 'action': True, 'trajectory': True} | 112 |

## Additions

| log | rows compared over variables in scope only | over the full ground state | open ties (full state) |
|---|---|---|---|
| b_3_true_1000 | [('dest(P,Location)', 20000)] | [] | [] |
| b_3_true_1001 | [('dest(P,Location)', 27000)] | [] | [] |
| b_3_true_1002 | [('dest(P,Location)', 17000)] | [] | [] |

## The groups labelled unexplained against the answer key

Answer key: `results/data_driven/e1/truth/truth.json`, kept set `hand (taxi.yaml)`, intrinsic reward, failure rule on. Groups are compared by identity: (abstract state, action).

| log | kept at the end | groups labelled unexplained | groups with another label | violating groups in the key | same set | only in the log | only in the key | logged rows in those groups / rows (share) |
|---|---|---|---|---|---|---|---|---|
| b_3_true_1000 | ['at(taxi,Location)', 'at(P,Location)', 'in(P,taxi)'] | 12 | [] | 12 | True | [] | [] | 638 / 413472 (0.00154) |
| b_3_true_1001 | ['at(taxi,Location)', 'at(P,Location)', 'in(P,taxi)'] | 12 | [] | 12 | True | [] | [] | 664 / 414409 (0.0016) |
| b_3_true_1002 | ['at(taxi,Location)', 'at(P,Location)', 'in(P,taxi)'] | 12 | [] | 12 | True | [] | [] | 607 / 412756 (0.00147) |

Hidden-type pairs per group and target (a pair is two different (values in scope, out-of-scope part) of the group seen with different outcomes; it is of the hidden type when the two differ in scope and also outside it):

- b_3_true_1000: {"((('l_0_0',),), (('l_0_7',),), ()) pickup / reward": 94, "((('l_0_0',),), (('l_0_7',),), ()) pickup / terminated": 94, "((('l_0_0',),), (('l_7_0',),), ()) pickup / reward": 86, "((('l_0_0',),), (('l_7_0',),), ()) pickup / terminated": 86, "((('l_0_0',),), (('l_7_5',),), ()) pickup / reward": 64, "((('l_0_0',),), (('l_7_5',),), ()) pickup / terminated": 64, "((('l_0_7',),), (('l_0_0',),), ()) pickup / reward": 139, "((('l_0_7',),), (('l_0_0',),), ()) pickup / terminated": 139, "((('l_0_7',),), (('l_7_0',),), ()) pickup / reward": 111, "((('l_0_7',),), (('l_7_0',),), ()) pickup / terminated": 111, "((('l_0_7',),), (('l_7_5',),), ()) pickup / reward": 68, "((('l_0_7',),), (('l_7_5',),), ()) pickup / terminated": 68, "((('l_7_0',),), (('l_0_0',),), ()) pickup / reward": 68, "((('l_7_0',),), (('l_0_0',),), ()) pickup / terminated": 68, "((('l_7_0',),), (('l_0_7',),), ()) pickup / reward": 141, "((('l_7_0',),), (('l_0_7',),), ()) pickup / terminated": 141, "((('l_7_0',),), (('l_7_5',),), ()) pickup / reward": 68, "((('l_7_0',),), (('l_7_5',),), ()) pickup / terminated": 68, "((('l_7_5',),), (('l_0_0',),), ()) pickup / reward": 158, "((('l_7_5',),), (('l_0_0',),), ()) pickup / terminated": 158, "((('l_7_5',),), (('l_0_7',),), ()) pickup / reward": 71, "((('l_7_5',),), (('l_0_7',),), ()) pickup / terminated": 71, "((('l_7_5',),), (('l_7_0',),), ()) pickup / reward": 147, "((('l_7_5',),), (('l_7_0',),), ()) pickup / terminated": 147}
- b_3_true_1001: {"((('l_0_0',),), (('l_0_7',),), ()) pickup / reward": 106, "((('l_0_0',),), (('l_0_7',),), ()) pickup / terminated": 106, "((('l_0_0',),), (('l_7_0',),), ()) pickup / reward": 128, "((('l_0_0',),), (('l_7_0',),), ()) pickup / terminated": 128, "((('l_0_0',),), (('l_7_5',),), ()) pickup / reward": 122, "((('l_0_0',),), (('l_7_5',),), ()) pickup / terminated": 122, "((('l_0_7',),), (('l_0_0',),), ()) pickup / reward": 121, "((('l_0_7',),), (('l_0_0',),), ()) pickup / terminated": 121, "((('l_0_7',),), (('l_7_0',),), ()) pickup / reward": 112, "((('l_0_7',),), (('l_7_0',),), ()) pickup / terminated": 112, "((('l_0_7',),), (('l_7_5',),), ()) pickup / reward": 98, "((('l_0_7',),), (('l_7_5',),), ()) pickup / terminated": 98, "((('l_7_0',),), (('l_0_0',),), ()) pickup / reward": 52, "((('l_7_0',),), (('l_0_0',),), ()) pickup / terminated": 52, "((('l_7_0',),), (('l_0_7',),), ()) pickup / reward": 73, "((('l_7_0',),), (('l_0_7',),), ()) pickup / terminated": 73, "((('l_7_0',),), (('l_7_5',),), ()) pickup / reward": 106, "((('l_7_0',),), (('l_7_5',),), ()) pickup / terminated": 106, "((('l_7_5',),), (('l_0_0',),), ()) pickup / reward": 185, "((('l_7_5',),), (('l_0_0',),), ()) pickup / terminated": 185, "((('l_7_5',),), (('l_0_7',),), ()) pickup / reward": 63, "((('l_7_5',),), (('l_0_7',),), ()) pickup / terminated": 63, "((('l_7_5',),), (('l_7_0',),), ()) pickup / reward": 132, "((('l_7_5',),), (('l_7_0',),), ()) pickup / terminated": 132}
- b_3_true_1002: {"((('l_0_0',),), (('l_0_7',),), ()) pickup / reward": 183, "((('l_0_0',),), (('l_0_7',),), ()) pickup / terminated": 183, "((('l_0_0',),), (('l_7_0',),), ()) pickup / reward": 70, "((('l_0_0',),), (('l_7_0',),), ()) pickup / terminated": 70, "((('l_0_0',),), (('l_7_5',),), ()) pickup / reward": 154, "((('l_0_0',),), (('l_7_5',),), ()) pickup / terminated": 154, "((('l_0_7',),), (('l_0_0',),), ()) pickup / reward": 86, "((('l_0_7',),), (('l_0_0',),), ()) pickup / terminated": 86, "((('l_0_7',),), (('l_7_0',),), ()) pickup / reward": 164, "((('l_0_7',),), (('l_7_0',),), ()) pickup / terminated": 164, "((('l_0_7',),), (('l_7_5',),), ()) pickup / reward": 73, "((('l_0_7',),), (('l_7_5',),), ()) pickup / terminated": 73, "((('l_7_0',),), (('l_0_0',),), ()) pickup / reward": 56, "((('l_7_0',),), (('l_0_0',),), ()) pickup / terminated": 56, "((('l_7_0',),), (('l_0_7',),), ()) pickup / reward": 100, "((('l_7_0',),), (('l_0_7',),), ()) pickup / terminated": 100, "((('l_7_0',),), (('l_7_5',),), ()) pickup / reward": 50, "((('l_7_0',),), (('l_7_5',),), ()) pickup / terminated": 50, "((('l_7_5',),), (('l_0_0',),), ()) pickup / reward": 88, "((('l_7_5',),), (('l_0_0',),), ()) pickup / terminated": 88, "((('l_7_5',),), (('l_0_7',),), ()) pickup / reward": 68, "((('l_7_5',),), (('l_0_7',),), ()) pickup / terminated": 68, "((('l_7_5',),), (('l_7_0',),), ()) pickup / reward": 152, "((('l_7_5',),), (('l_7_0',),), ()) pickup / terminated": 152}

## Conflicts at the end with the full ground state compared

Conflicts with support two. A group is an (abstract state, action); a conflict is a group and a target.

| log | kept | groups | conflicts by status | by target and status | groups by status | hidden-type pairs per conflict | in-scope variables named | out-of-scope predicates that differ |
|---|---|---|---|---|---|---|---|---|
| b_3_true_1000 | ['at(taxi,Location)', 'at(P,Location)', 'in(P,taxi)'] | 12 | {'explained': 0, 'tie': 0, 'hidden': 0, 'unexplained': 24} | {'reward / unexplained': 12, 'terminated / unexplained': 12} | {'unexplained': 12} | {'min': 64, 'median': 90.0, 'max': 158, 'conflicts_with_none': 0} | {'(none)': 24} | {'at | dest': 8, 'at | delivered': 4, 'delivered | dest': 4, 'at | delivered | dest': 6, 'at': 2} |
| b_3_true_1001 | ['at(taxi,Location)', 'at(P,Location)', 'in(P,taxi)'] | 12 | {'explained': 0, 'tie': 0, 'hidden': 0, 'unexplained': 24} | {'reward / unexplained': 12, 'terminated / unexplained': 12} | {'unexplained': 12} | {'min': 52, 'median': 109.0, 'max': 185, 'conflicts_with_none': 0} | {'(none)': 24} | {'at | delivered': 2, 'at | delivered | dest': 16, 'at': 2, 'delivered | dest': 2, 'at | dest': 2} |
| b_3_true_1002 | ['at(taxi,Location)', 'at(P,Location)', 'in(P,taxi)'] | 12 | {'explained': 0, 'tie': 0, 'hidden': 0, 'unexplained': 24} | {'reward / unexplained': 12, 'terminated / unexplained': 12} | {'unexplained': 12} | {'min': 50, 'median': 87.0, 'max': 183, 'conflicts_with_none': 0} | {'(none)': 24} | {'at | delivered | dest': 6, 'at | dest': 14, 'at': 2, 'at | delivered': 2} |

## The groups left after `dest(P,Location)` is added, labelled over variables in scope only

Conflicts with support two. A group is an (abstract state, action); a conflict is a group and a target.

| log | kept | groups | conflicts by status | by target and status | groups by status | hidden-type pairs per conflict | in-scope variables named | out-of-scope predicates that differ |
|---|---|---|---|---|---|---|---|---|
| b_3_true_1000 | ['at(taxi,Location)', 'at(P,Location)', 'in(P,taxi)', 'dest(P,Location)'] | 35 | {'explained': 0, 'tie': 0, 'hidden': 0, 'unexplained': 70} | {'reward / unexplained': 35, 'terminated / unexplained': 35} | {'unexplained': 35} | {'min': 0, 'median': 0.0, 'max': 0, 'conflicts_with_none': 70} | {'(none)': 70} | {} |
| b_3_true_1001 | ['at(taxi,Location)', 'at(P,Location)', 'in(P,taxi)', 'dest(P,Location)'] | 35 | {'explained': 0, 'tie': 0, 'hidden': 0, 'unexplained': 70} | {'reward / unexplained': 35, 'terminated / unexplained': 35} | {'unexplained': 35} | {'min': 0, 'median': 0.0, 'max': 0, 'conflicts_with_none': 70} | {'(none)': 70} | {} |
| b_3_true_1002 | ['at(taxi,Location)', 'at(P,Location)', 'in(P,taxi)', 'dest(P,Location)'] | 31 | {'explained': 0, 'tie': 0, 'hidden': 0, 'unexplained': 62} | {'reward / unexplained': 31, 'terminated / unexplained': 31} | {'unexplained': 31} | {'min': 0, 'median': 0.0, 'max': 0, 'conflicts_with_none': 62} | {'(none)': 62} | {} |

## The same groups, labelled over the full ground state

Conflicts with support two. A group is an (abstract state, action); a conflict is a group and a target.

| log | kept | groups | conflicts by status | by target and status | groups by status | hidden-type pairs per conflict | in-scope variables named | out-of-scope predicates that differ |
|---|---|---|---|---|---|---|---|---|
| b_3_true_1000 | ['at(taxi,Location)', 'at(P,Location)', 'in(P,taxi)', 'dest(P,Location)'] | 35 | {'explained': 0, 'tie': 0, 'hidden': 0, 'unexplained': 70} | {'reward / unexplained': 35, 'terminated / unexplained': 35} | {'unexplained': 35} | {'min': 0, 'median': 0.0, 'max': 0, 'conflicts_with_none': 70} | {'(none)': 70} | {'at | dest': 18, 'at | delivered': 8, 'delivered | dest': 8, 'at | delivered | dest': 32, 'at': 4} |
| b_3_true_1001 | ['at(taxi,Location)', 'at(P,Location)', 'in(P,taxi)', 'dest(P,Location)'] | 35 | {'explained': 0, 'tie': 0, 'hidden': 0, 'unexplained': 70} | {'reward / unexplained': 35, 'terminated / unexplained': 35} | {'unexplained': 35} | {'min': 0, 'median': 0.0, 'max': 0, 'conflicts_with_none': 70} | {'(none)': 70} | {'at | delivered': 2, 'at | delivered | dest': 38, 'at': 2, 'delivered | dest': 16, 'at | dest': 12} |
| b_3_true_1002 | ['at(taxi,Location)', 'at(P,Location)', 'in(P,taxi)', 'dest(P,Location)'] | 31 | {'explained': 0, 'tie': 0, 'hidden': 0, 'unexplained': 62} | {'reward / unexplained': 31, 'terminated / unexplained': 31} | {'unexplained': 31} | {'min': 0, 'median': 0.0, 'max': 0, 'conflicts_with_none': 62} | {'(none)': 62} | {'at | delivered | dest': 24, 'at | dest': 22, 'at': 2, 'delivered': 4, 'delivered | dest': 8, 'at | delivered': 2} |

## Example conflicts with their out-of-scope difference (full ground state, after `dest(P,Location)`)

- b_3_true_1000: target reward, status unexplained, action pickup, key ((('l_0_0',),), (('l_0_7',),), (), (('l_7_0',),)); in scope: []; out of scope, row 1: ['at(Q,l_0_0)', 'dest(Q,l_7_0)']; row 2: ['at(Q,l_7_0)', 'dest(Q,l_7_5)']; rows (trajectory, step): [[2, 2088], [26, 25776]]
- b_3_true_1000: target reward, status unexplained, action pickup, key ((('l_7_5',),), (('l_7_0',),), (), (('l_0_0',),)); in scope: []; out of scope, row 1: ['at(Q,l_7_5)']; row 2: ['at(Q,l_0_0)', 'delivered(Q)']; rows (trajectory, step): [[3, 3220], [3, 3744]]
- b_3_true_1001: target reward, status unexplained, action pickup, key ((('l_7_0',),), (('l_7_5',),), (), (('l_0_0',),)); in scope: []; out of scope, row 1: ['at(Q,l_0_0)', 'at(Q,l_0_7)']; row 2: ['at(Q,l_7_0)', 'delivered(Q)']; rows (trajectory, step): [[0, 198], [30, 29681]]
- b_3_true_1001: target reward, status unexplained, action pickup, key ((('l_0_7',),), (('l_7_5',),), (), (('l_0_0',),)); in scope: []; out of scope, row 1: ['at(Q,l_0_0)', 'dest(Q,l_7_0)', 'dest(Q,l_7_5)']; row 2: ['at(Q,l_7_0)', 'delivered(Q)', 'dest(Q,l_0_7)']; rows (trajectory, step): [[0, 348], [106, 73045]]
- b_3_true_1002: target reward, status unexplained, action pickup, key ((('l_7_5',),), (('l_7_0',),), (), (('l_0_0',),)); in scope: []; out of scope, row 1: ['at(Q,l_0_7)', 'dest(Q,l_7_0)']; row 2: ['at(Q,l_0_0)', 'delivered(Q)', 'dest(Q,l_0_0)']; rows (trajectory, step): [[1, 1006], [49, 45036]]
- b_3_true_1002: target reward, status unexplained, action pickup, key ((('l_0_7',),), (('l_0_0',),), (), (('l_7_5',),)); in scope: []; out of scope, row 1: ['at(Q,l_0_7)', 'dest(Q,l_7_0)']; row 2: ['at(Q,l_7_0)', 'dest(Q,l_0_0)', 'dest(Q,l_0_7)']; rows (trajectory, step): [[2, 2121], [74, 57987]]
