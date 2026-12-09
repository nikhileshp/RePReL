# E2 part b: variables that are never tested, and why

Git hash `47cca7e`; learner logs of E1b and E1d (80 logs), in scope. Domain type: deterministic. The exact table sets state (`uv run python scripts/data_driven_e2.py --what exact --workers 2`, 223.9 s); the logs do not.

"Constant in scope": one value in all in-scope rows of every log. "Varying but not within any cell": more than one value in some log, and 0 comparisons in every cell of every log at 1,000,000 steps.

## Kept set H

| hidden variable | distinct values in scope (per log) | logs where it is constant | comparisons at 1,000,000 steps (per log) | status |
|---|---|---|---|---|
| `dest(P,Location)` | 4 to 4 | 0/80 | 121016 to 136318 | tested in every log |
| `delivered(P)` | 1 to 1 | 80/80 | 0 to 0 | never tested: constant in scope |
| `others:required` | 2 to 2 | 0/80 | 113262 to 144685 | tested in every log |
| `others:on_agent_cell` | 2 to 2 | 0/80 | 93 to 5342 | tested in every log |
| `others:count` | 2 to 3 | 0/80 | 134747 to 153881 | tested in every log |
| `others:in_taxi` | 1 to 1 | 80/80 | 0 to 0 | never tested: constant in scope |

## Kept set N2

| hidden variable | distinct values in scope (per log) | logs where it is constant | comparisons at 1,000,000 steps (per log) | status |
|---|---|---|---|---|
| `dest(P,Location)` | 4 to 4 | 0/80 | 121080 to 136320 | tested in every log |
| `delivered(P)` | 1 to 1 | 80/80 | 0 to 0 | never tested: constant in scope |
| `others:required` | 2 to 2 | 0/80 | 109465 to 144403 | tested in every log |
| `others:count` | 2 to 3 | 0/80 | 133699 to 149631 | tested in every log |
| `others:in_taxi` | 1 to 1 | 80/80 | 0 to 0 | never tested: constant in scope |

## The exact table against the logs

Per passenger count: distinct values of the variable over all in-scope states (exact), and the cells in which it takes at least two values: in the exact table, in at least one of the 20 learner logs of a setting (E1b and E1d seeds together), and per log.

| passengers | failure | kept set | hidden variable | values in scope, exact | values in scope, logs (most) | cells where it varies, exact | in at least one of 20 logs | per log (mean) | exact cells never seen varying | log cells not in the exact table |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | on | H | `dest(P,Location)` | 4 | 4 | 1320 | 1320 | 1320 | 0 | 0 |
| 2 | off | H | `dest(P,Location)` | 4 | 4 | 1320 | 1320 | 1320 | 0 | 0 |
| 2 | on | H | `delivered(P)` | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | off | H | `delivered(P)` | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | on | H | `others:required` | 2 | 2 | 1320 | 1320 | 1316 | 0 | 0 |
| 2 | off | H | `others:required` | 2 | 2 | 1320 | 1320 | 1311 | 0 | 0 |
| 2 | on | H | `others:on_agent_cell` | 2 | 2 | 72 | 72 | 56 | 0 | 0 |
| 2 | off | H | `others:on_agent_cell` | 2 | 2 | 72 | 72 | 53 | 0 | 0 |
| 2 | on | H | `others:count` | 2 | 2 | 1320 | 1320 | 1316 | 0 | 0 |
| 2 | off | H | `others:count` | 2 | 2 | 1320 | 1320 | 1311 | 0 | 0 |
| 2 | on | H | `others:in_taxi` | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | off | H | `others:in_taxi` | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | on | N2 | `dest(P,Location)` | 4 | 4 | 1392 | 1390 | 1350 | 2 | 0 |
| 2 | off | N2 | `dest(P,Location)` | 4 | 4 | 1392 | 1387 | 1344 | 5 | 0 |
| 2 | on | N2 | `delivered(P)` | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | off | N2 | `delivered(P)` | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | on | N2 | `others:required` | 2 | 2 | 1320 | 1320 | 1315 | 0 | 0 |
| 2 | off | N2 | `others:required` | 2 | 2 | 1320 | 1320 | 1310 | 0 | 0 |
| 2 | on | N2 | `others:count` | 2 | 2 | 1320 | 1320 | 1315 | 0 | 0 |
| 2 | off | N2 | `others:count` | 2 | 2 | 1320 | 1320 | 1310 | 0 | 0 |
| 2 | on | N2 | `others:in_taxi` | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | off | N2 | `others:in_taxi` | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 3 | on | H | `dest(P,Location)` | 4 | 4 | 1320 | 1320 | 1320 | 0 | 0 |
| 3 | off | H | `dest(P,Location)` | 4 | 4 | 1320 | 1320 | 1319 | 0 | 0 |
| 3 | on | H | `delivered(P)` | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 3 | off | H | `delivered(P)` | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 3 | on | H | `others:required` | 2 | 2 | 1320 | 1320 | 1312 | 0 | 0 |
| 3 | off | H | `others:required` | 2 | 2 | 1320 | 1320 | 1273 | 0 | 0 |
| 3 | on | H | `others:on_agent_cell` | 2 | 2 | 72 | 72 | 72 | 0 | 0 |
| 3 | off | H | `others:on_agent_cell` | 2 | 2 | 72 | 72 | 72 | 0 | 0 |
| 3 | on | H | `others:count` | 3 | 3 | 1320 | 1320 | 1320 | 0 | 0 |
| 3 | off | H | `others:count` | 3 | 3 | 1320 | 1320 | 1312 | 0 | 0 |
| 3 | on | H | `others:in_taxi` | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 3 | off | H | `others:in_taxi` | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 3 | on | N2 | `dest(P,Location)` | 4 | 4 | 1392 | 1392 | 1392 | 0 | 0 |
| 3 | off | N2 | `dest(P,Location)` | 4 | 4 | 1392 | 1392 | 1391 | 0 | 0 |
| 3 | on | N2 | `delivered(P)` | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 3 | off | N2 | `delivered(P)` | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 3 | on | N2 | `others:required` | 2 | 2 | 1320 | 1320 | 1312 | 0 | 0 |
| 3 | off | N2 | `others:required` | 2 | 2 | 1320 | 1320 | 1273 | 0 | 0 |
| 3 | on | N2 | `others:count` | 3 | 3 | 1392 | 1392 | 1386 | 0 | 0 |
| 3 | off | N2 | `others:count` | 3 | 3 | 1392 | 1392 | 1373 | 0 | 0 |
| 3 | on | N2 | `others:in_taxi` | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 3 | off | N2 | `others:in_taxi` | 1 | 1 | 0 | 0 | 0 | 0 | 0 |

## Predictions of part b

| id | prediction | result | number |
|---|---|---|---|
| b1 | `delivered(P)` and the control variable `others:in_taxi` are constant in scope in all 80 learner logs | held | constant in all 80 logs: ['delivered(P)', 'others:in_taxi'] |
| b2 | no hidden variable is "varying but not within any cell": the four others have comparisons above 0 at 1,000,000 steps in every log, under H | held | logs with 0 comparisons: {'dest(P,Location)': 0, 'others:required': 0, 'others:on_agent_cell': 0, 'others:count': 0} |
| b3 | among in-scope states the exact table varies no hidden variable that the 20 logs of a setting never vary | held | variables the exact table varies and the logs never do: none |

