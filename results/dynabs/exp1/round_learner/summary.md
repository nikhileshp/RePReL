# Last round's learner against the final training (Taxi, 1b = 1g)

Last round: its learner trains on the final abstraction, 100,000 steps, domain schedule (0.75 to 0.01 over 2,000 episodes); success of its last evaluation (20 episodes, exploration 0.01). Final training: 100,000 steps on the same abstraction; domain schedule (record, 20 episodes), fitted schedule over 200 episodes (`llm/llama3.3-70b/subtasks/fitted`), fitted over its 20-episode evaluation (`sweep/steps_100000/fitted`, seeds 3000-3004, 2 and 3 passengers only). 1b and 1g have the same rounds in all 30 runs (checked evaluation by evaluation).

| passengers | rounds | last round, median (min-max) | final, domain | final, fitted (200 ep.) | final, fitted (20 ep., 5 seeds) | runs last round = fitted (200 ep.) |
|---|---|---|---|---|---|---|
| 1 | 2 | 0.975 (0.90-1.00) | 1.000 | 1.000 | - | 4 of 10 |
| 2 | 2 | 0.950 (0.85-1.00) | 0.900 | 1.000 | 1.000 | 2 of 10 |
| 3 | 2-3 | 0.725 (0.55-1.00) | 0.775 | 1.000 | 1.000 | 0 of 10 |

## Per run

| passengers | seed | rounds | last round | final, domain | final, fitted (200 ep.) | final, fitted (20 ep.) |
|---|---|---|---|---|---|---|
| 1 | 3000 | 2 | 1.00 | 0.95 | 1.000 | - |
| 1 | 3001 | 2 | 1.00 | 1.00 | 1.000 | - |
| 1 | 3002 | 2 | 0.95 | 1.00 | 1.000 | - |
| 1 | 3003 | 2 | 0.90 | 1.00 | 1.000 | - |
| 1 | 3004 | 2 | 1.00 | 1.00 | 1.000 | - |
| 1 | 3005 | 2 | 0.95 | 1.00 | 1.000 | - |
| 1 | 3006 | 2 | 0.95 | 1.00 | 1.000 | - |
| 1 | 3007 | 2 | 1.00 | 1.00 | 1.000 | - |
| 1 | 3008 | 2 | 1.00 | 1.00 | 0.990 | - |
| 1 | 3009 | 2 | 0.95 | 1.00 | 1.000 | - |
| 2 | 3000 | 2 | 1.00 | 0.95 | 1.000 | 0.95 |
| 2 | 3001 | 2 | 1.00 | 0.80 | 0.995 | 1.00 |
| 2 | 3002 | 2 | 0.95 | 0.80 | 1.000 | 1.00 |
| 2 | 3003 | 2 | 1.00 | 0.95 | 1.000 | 1.00 |
| 2 | 3004 | 2 | 0.90 | 1.00 | 1.000 | 1.00 |
| 2 | 3005 | 2 | 0.85 | 0.85 | 0.995 | - |
| 2 | 3006 | 2 | 0.95 | 0.95 | 1.000 | - |
| 2 | 3007 | 2 | 0.95 | 0.90 | 0.995 | - |
| 2 | 3008 | 2 | 0.90 | 0.90 | 0.995 | - |
| 2 | 3009 | 2 | 0.85 | 0.90 | 1.000 | - |
| 3 | 3000 | 3 | 0.70 | 0.90 | 1.000 | 1.00 |
| 3 | 3001 | 2 | 1.00 | 0.95 | 0.985 | 1.00 |
| 3 | 3002 | 2 | 0.80 | 0.70 | 1.000 | 1.00 |
| 3 | 3003 | 2 | 0.95 | 1.00 | 0.990 | 1.00 |
| 3 | 3004 | 2 | 0.90 | 0.70 | 1.000 | 1.00 |
| 3 | 3005 | 2 | 0.55 | 0.65 | 0.985 | - |
| 3 | 3006 | 2 | 0.70 | 0.85 | 1.000 | - |
| 3 | 3007 | 2 | 0.60 | 0.85 | 0.995 | - |
| 3 | 3008 | 2 | 0.70 | 0.65 | 1.000 | - |
| 3 | 3009 | 2 | 0.75 | 0.55 | 1.000 | - |
