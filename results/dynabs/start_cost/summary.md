# Cost of each start (Table 2 protocol; median (min to max) over seeds)

Steps are environment steps, every round and the final training counted in order. *To final abstraction*: steps of the rounds before the abstraction last changed. *To 0.9*: first evaluation with success >= 0.9. Script `scripts/dynabs_start_cost.py`; per run `runs.csv`.

| Setting | Start | Runs | Rounds | To final abstraction | To 0.9 | Final success |
|---|---|---|---|---|---|---|
| taxi_p1 | empty | 10 | 2 (2 to 2) | 100,612 (100,102 to 100,921) | 110,486 (105,222 to 125,127) | 1.00 (1.00 to 1.00) |
| taxi_p1 | LLM | 10 | 2 (2 to 2) | 100,612 (100,102 to 100,921) | 110,486 (105,222 to 125,127) | 1.00 (1.00 to 1.00) |
| taxi_p1 | PDDL | 10 | 2 (2 to 2) | 100,024 (100,000 to 100,045) | 90,019 (85,006 to 95,016) | 1.00 (1.00 to 1.00) |
| taxi_p2 | empty | 10 | 2 (2 to 2) | 100,399 (100,000 to 100,996) | 105,540 (105,073 to 111,069) | 1.00 (1.00 to 1.00) |
| taxi_p2 | LLM | 10 | 2 (2 to 3) | 100,399 (100,000 to 100,996) | 105,540 (105,073 to 111,069) | 1.00 (1.00 to 1.00) |
| taxi_p2 | PDDL | 10 | 2 (2 to 2) | 100,088 (100,004 to 100,133) | 100,081 (95,001 to 105,317) | 1.00 (1.00 to 1.00) |
| taxi_p3 | empty | 10 | 2 (2 to 3) | 100,000 (100,000 to 200,773) | 105,121 (105,065 to 205,812) | 1.00 (1.00 to 1.00) |
| taxi_p3 | LLM | 10 | 2 (2 to 3) | 100,000 (100,000 to 200,773) | 105,121 (105,065 to 205,812) | 1.00 (1.00 to 1.00) |
| taxi_p3 | PDDL | 10 | 2 (2 to 2) | 100,118 (100,003 to 100,355) | 105,178 (100,142 to 105,597) | 1.00 (1.00 to 1.00) |
| office | empty | 10 | 2 (2 to 2) | 100,234 (100,014 to 100,271) | not reached (10/10) | 0.00 (0.00 to 0.10) |
| office | LLM | 10 | 2 (2 to 2) | 100,064 (100,017 to 100,233) | 105,094 (50,032 to 105,355) | 1.00 (1.00 to 1.00) |
| office | PDDL | 10 | 2 (2 to 2) | 100,022 (100,001 to 100,083) | 45,079 (35,055 to 50,071) | 1.00 (1.00 to 1.00) |
| boxworld | empty | 10 | 4 (4 to 4) | 100,116 (100,009 to 100,180) | 122,639 (105,083 to 150,234) | 0.85 (0.70 to 1.00) |
| boxworld | LLM | 10 | 4 (4 to 4) | 100,180 (100,022 to 300,139) | 110,240 (105,113 to 130,134) | 0.85 (0.75 to 0.95) |
| boxworld | PDDL | 10 | 4 (4 to 4) | 100,075 (100,015 to 100,167) | 120,216 (105,086 to 145,138) | 0.90 (0.75 to 0.95) |
| office (random items) | empty | 10 | 2 (2 to 2) | 100,176 (100,019 to 100,274) | not reached (10/10) | 0.00 (0.00 to 0.10) |
| office (random items) | LLM | 10 | 2 (2 to 2) | 100,118 (100,027 to 100,207) | not reached (10/10) | 0.25 (0.05 to 0.40) |

## Office: `at(X,Location) -> with(X)'` in pickup

Round: the update after which the edge is first in the DBN (-1: in the start).

| Items | Start | Runs | In the start | Added (round: runs) | In final DBN |
|---|---|---|---|---|---|
| fixed | empty | 10 | 0 | none | 0 |
| fixed | LLM | 10 | 10 | none | 10 |
| fixed | PDDL | 10 | 10 | none | 10 |
| random | empty | 10 | 0 | none | 0 |
| random | LLM | 10 | 10 | none | 10 |
