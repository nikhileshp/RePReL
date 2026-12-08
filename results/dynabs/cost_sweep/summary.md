# Loop cost vs steps per round (stored sweep, Taxi, seeds 3000-3004; no new run)

Failed = fitted final success < 0.9. Ratio over solved runs only. Redundant final steps: final training whose abstraction (every operator's DBN) equals the last round's.

Ratio *match* (main): D-FOCI's smallest budget reaching the loop run's own success; *solve* (secondary): reaching 0.9. Loop steps = rounds + final training; the 1b top-two retrainings are a post-run check, listed apart and not counted. Missing edges: `missing_compared` (as README 3b).

Counterfactual columns (runs whose final DBNs equal the last round's): the last round's learner as the final policy, its success (last evaluation), how many equal the fitted final training's success, how many have the same evaluation history as the final training with the domain's schedule, the cost without the final training, and the ratio to match recomputed with them.

| steps/round | cond. | p | solved / runs | success, median | total loop steps, median | ratio match, median (min-max) | ratio solve, median (min-max) | 1b top-two check steps, total | missing edges, total (runs with any) | runs with final = last round | redundant final steps, total | last-round success, median (min-max) | last round = final success | last-round history = final (domain sched.) | cost without final, median | solved without final | ratio match without final, median (min-max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2,000 | 1b | 2 | 0/5 | 0.0 | 106,000 | - | - | 21,921 | 26 (5) | 4/5 | 400,000 | 0.00 (0.00-0.00) | 4/4 | 0/4 | 6,198 | 0/4 | - |
| 2,000 | 1b | 3 | 0/5 | 0.0 | 106,000 | - | - | 20,000 | 26 (5) | 3/5 | 300,000 | 0.00 (0.00-0.00) | 3/3 | 0/3 | 6,000 | 0/3 | - |
| 2,000 | 1g | 2 | 0/5 | 0.0 | 106,000 | - | - | 0 | 26 (5) | 5/5 | 500,000 | 0.00 (0.00-0.00) | 5/5 | 0/5 | 6,000 | 0/5 | - |
| 2,000 | 1g | 3 | 0/5 | 0.0 | 104,000 | - | - | 0 | 28 (5) | 5/5 | 500,000 | 0.00 (0.00-0.00) | 5/5 | 0/5 | 4,000 | 0/5 | - |
| 5,000 | 1b | 2 | 1/5 | 0.0 | 110,000 | 1.21 (1.21-1.21) | 1.61 (1.61-1.61) | 51,836 | 18 (4) | 5/5 | 500,000 | 0.00 (0.00-0.00) | 4/5 | 0/5 | 10,000 | 0/5 | - |
| 5,000 | 1b | 3 | 0/5 | 0.0 | 115,000 | - | - | 50,000 | 22 (5) | 5/5 | 500,000 | 0.00 (0.00-0.00) | 5/5 | 0/5 | 15,000 | 0/5 | - |
| 5,000 | 1g | 2 | 0/5 | 0.0 | 110,000 | - | - | 0 | 20 (5) | 5/5 | 500,000 | 0.00 (0.00-0.00) | 5/5 | 0/5 | 10,000 | 0/5 | - |
| 5,000 | 1g | 3 | 0/5 | 0.0 | 115,000 | - | - | 0 | 22 (5) | 5/5 | 500,000 | 0.00 (0.00-0.00) | 5/5 | 0/5 | 15,000 | 0/5 | - |
| 10,000 | 1b | 2 | 3/5 | 1.0 | 130,413 | 1.52 (1.30-1.75) | 1.75 (1.74-2.02) | 103,970 | 8 (2) | 5/5 | 500,000 | 0.00 (0.00-0.00) | 2/5 | 0/5 | 30,413 | 0/5 | - |
| 10,000 | 1b | 3 | 0/5 | 0.0 | 120,000 | - | - | 100,000 | 17 (5) | 4/5 | 400,000 | 0.00 (0.00-0.00) | 4/4 | 0/4 | 25,000 | 0/4 | - |
| 10,000 | 1g | 2 | 3/5 | 1.0 | 130,413 | 1.52 (1.30-1.75) | 1.75 (1.74-2.02) | 0 | 8 (2) | 5/5 | 500,000 | 0.00 (0.00-0.00) | 2/5 | 0/5 | 30,413 | 0/5 | - |
| 10,000 | 1g | 3 | 0/5 | 0.0 | 120,000 | - | - | 0 | 18 (5) | 5/5 | 500,000 | 0.00 (0.00-0.00) | 5/5 | 0/5 | 20,000 | 0/5 | - |
| 25,000 | 1b | 2 | 4/5 | 1.0 | 150,971 | 1.88 (1.51-2.02) | 2.01 (1.76-2.69) | 253,867 | 2 (1) | 5/5 | 500,000 | 0.00 (0.00-0.00) | 1/5 | 0/5 | 50,971 | 0/5 | - |
| 25,000 | 1b | 3 | 3/5 | 1.0 | 175,839 | 2.01 (2.01-2.01) | 2.67 (2.01-2.68) | 253,098 | 4 (2) | 5/5 | 500,000 | 0.00 (0.00-0.00) | 2/5 | 0/5 | 75,839 | 0/5 | - |
| 25,000 | 1g | 2 | 4/5 | 1.0 | 150,971 | 1.88 (1.51-2.02) | 2.01 (1.76-2.69) | 0 | 2 (1) | 5/5 | 500,000 | 0.00 (0.00-0.00) | 1/5 | 0/5 | 50,971 | 0/5 | - |
| 25,000 | 1g | 3 | 3/5 | 1.0 | 175,839 | 2.01 (2.01-2.01) | 2.67 (2.01-2.68) | 0 | 4 (2) | 5/5 | 500,000 | 0.00 (0.00-0.00) | 2/5 | 0/5 | 75,839 | 0/5 | - |
| 100,000 | 1b | 2 | 5/5 | 1.0 | 300,829 | 3.01 (3.00-4.01) | 4.00 (3.00-4.01) | 1,000,632 | 0 (0) | 5/5 | 500,000 | 1.00 (0.90-1.00) | 2/5 | 0/5 | 200,829 | 5/5 | 2.34 (2.00-2.68) |
| 100,000 | 1b | 3 | 5/5 | 1.0 | 300,212 | 4.00 (3.00-4.01) | 4.00 (4.00-5.35) | 1,001,021 | 0 (0) | 5/5 | 500,000 | 0.90 (0.70-1.00) | 1/5 | 0/5 | 200,212 | 3/5 | 2.67 (2.00-2.68) |
| 100,000 | 1g | 2 | 5/5 | 1.0 | 300,829 | 3.01 (3.00-4.01) | 4.00 (3.00-4.01) | 0 | 0 (0) | 5/5 | 500,000 | 1.00 (0.90-1.00) | 2/5 | 0/5 | 200,829 | 5/5 | 2.34 (2.00-2.68) |
| 100,000 | 1g | 3 | 5/5 | 1.0 | 300,212 | 4.00 (3.00-4.01) | 4.00 (4.00-5.35) | 0 | 0 (0) | 5/5 | 500,000 | 0.90 (0.70-1.00) | 1/5 | 0/5 | 200,212 | 3/5 | 2.67 (2.00-2.68) |

Per run: `runs.csv`; last-round curves: `last_round_curves.csv`. Figure: `cost.png` / `cost.pdf`.
