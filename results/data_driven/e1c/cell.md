# The cell that 2 passengers never back twice: taxi on `l_7_0`, P at `l_0_0`, action `pickup`

Git hash `7880252`; `uv run python scripts/data_driven_e1c.py --what cell`. Stored rows of the learner, failure on, 2 passengers, in-scope rows. Domain type: deterministic. Nothing was run.

## Rows of the cell per seed, by outcome

| seed | rows in the cell | outcomes (most frequent first) |
|---|---|---|
| 0 | 28 | continues (reward -0.1): 28 rows in 12 trajectories |
| 1 | 26 | continues (reward -0.1): 25 rows in 15 trajectories; fails (reward -11.1): 1 rows in 1 trajectories |
| 2 | 22 | continues (reward -0.1): 22 rows in 15 trajectories |
| 3 | 35 | continues (reward -0.1): 34 rows in 18 trajectories; fails (reward -11.1): 1 rows in 1 trajectories |
| 4 | 39 | continues (reward -0.1): 38 rows in 23 trajectories; fails (reward -11.1): 1 rows in 1 trajectories |
| 5 | 31 | continues (reward -0.1): 30 rows in 17 trajectories; fails (reward -11.1): 1 rows in 1 trajectories |
| 6 | 32 | continues (reward -0.1): 31 rows in 17 trajectories; fails (reward -11.1): 1 rows in 1 trajectories |
| 7 | 24 | continues (reward -0.1): 23 rows in 15 trajectories; fails (reward -11.1): 1 rows in 1 trajectories |
| 8 | 34 | continues (reward -0.1): 33 rows in 14 trajectories; fails (reward -11.1): 1 rows in 1 trajectories |
| 9 | 31 | continues (reward -0.1): 30 rows in 18 trajectories; fails (reward -11.1): 1 rows in 1 trajectories |

## Every row of the rarer outcome

| seed | step | trajectory (episode) | instance | outcome (reward) | lifted values of the row |
|---|---|---|---|---|---|
| 1 | 6031 | 6 | pickup(p1) | fails (-11.1) | dest(P,Location) = (('l_7_0',),), others:required = True, others:on_agent_cell = True, others:count = 1, others:in_taxi = False |
| 3 | 19386 | 19 | pickup(p1) | fails (-11.1) | dest(P,Location) = (('l_7_0',),), others:required = True, others:on_agent_cell = True, others:count = 1, others:in_taxi = False |
| 4 | 15224 | 15 | pickup(p1) | fails (-11.1) | dest(P,Location) = (('l_0_7',),), others:required = True, others:on_agent_cell = True, others:count = 1, others:in_taxi = False |
| 5 | 3667 | 4 | pickup(p1) | fails (-11.1) | dest(P,Location) = (('l_7_0',),), others:required = True, others:on_agent_cell = True, others:count = 1, others:in_taxi = False |
| 6 | 14573 | 15 | pickup(p1) | fails (-11.1) | dest(P,Location) = (('l_7_0',),), others:required = True, others:on_agent_cell = True, others:count = 1, others:in_taxi = False |
| 7 | 9081 | 9 | pickup(p1) | fails (-11.1) | dest(P,Location) = (('l_7_5',),), others:required = True, others:on_agent_cell = True, others:count = 1, others:in_taxi = False |
| 8 | 40900 | 48 | pickup(p1) | fails (-11.1) | dest(P,Location) = (('l_0_7',),), others:required = True, others:on_agent_cell = True, others:count = 1, others:in_taxi = False |
| 9 | 7784 | 8 | pickup(p1) | fails (-11.1) | dest(P,Location) = (('l_0_7',),), others:required = True, others:on_agent_cell = True, others:count = 1, others:in_taxi = False |

Wall time 3 s.
