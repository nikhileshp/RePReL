# Box World runs per tie rule (README 3e)

6 x 6, two locks, fixed colours; patience 3, cap 10; not graded: no answer key yet.

| rule | cond. | runs | rounds (median) | Q-table entries (median) | success, fitted (median; min-max) | steps to 0.9 of final success (median) | missing / wrong / spurious (total) |
|---|---|---|---|---|---|---|---|
| (i) persist2 | 1b | 10 | 6.0 | 14,512 | 0.225; 0.05-0.35 | 20086.5 | - |
| (i) persist2 | 1g | 10 | 6.0 | 13,686 | 0.225; 0.1-0.45 | 5167.0 | - |
| (ii) coarsest | 1b | 10 | 4.0 | 4,788 | 0.475; 0.4-0.7 | 82548.5 | - |
| (ii) coarsest | 1g | 10 | 4.0 | 2,278 | 0.7; 0.55-0.8 | 75016.0 | - |
| (iii) 1c | 1c | 10 | 4.0 | 12,878 | 0.25; 0.05-0.3 | 22633.0 | - |

Kept predicates per run: `summary.csv`.
