# Diagnostic runs (~/cw_diag_dirp), eps floor 0.3, 2M steps

| run | seed | last-5 | peak@step | final step | plain refinedrop last-5 / peak (all-types batch) |
|---|---|---|---|---|---|
| refinedrop+dirP | 0 | 0.10 | 0.35@1100k | 2000k | 0.01 / 0.10 |
| refinedrop+dirP | 1 | 0.07 | 0.35@140k | 2000k | 0.01 / 0.10 |
| refinedrop+dirP | 2 | 0.14 | 0.40@800k | 2000k | 0.04 / 0.10 |
| refinedrop+dirP | 3 | 0.08 | 0.35@60k | 2000k | 0.01 / 0.10 |
| refinedrop+dirP | 4 | 0.15 | 0.35@300k | 2000k | 0.03 / 0.05 |
| forge (rerun) | 2 | 0.01 | 0.05@240k | 2000k | original forge s2: 0.01 / 0.05 |

## forge s2: failed eval episodes by the operator active at the end (20 episodes per eval)

| step | success | failed in pick | failed in go_to | other | go_to started | on-hammer states | pickup taken | greedy pickup | mean Q(pickup) | mean max Q | max Q - Q(pickup) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0k | 0.00 | 20 | 0 | 0 | 0 | 1 | 0.000 | 0.000 | -0.135 | 0.097 | 0.232 |
| 200k | 0.00 | 20 | 0 | 0 | 0 | 1 | 0.000 | 0.000 | -0.149 | -0.057 | 0.092 |
| 400k | 0.00 | 20 | 0 | 0 | 0 | 0 | - | - | - | - | - |
| 600k | 0.05 | 19 | 0 | 0 | 2 | 55 | 0.036 | 0.000 | 1.526 | 1.627 | 0.102 |
| 800k | 0.00 | 20 | 0 | 0 | 0 | 97 | 0.000 | 0.000 | -5.096 | -4.997 | 0.098 |
| 1000k | 0.00 | 20 | 0 | 0 | 0 | 0 | - | - | - | - | - |
| 1201k | 0.00 | 20 | 0 | 0 | 0 | 150 | 0.000 | 0.000 | -4.896 | -4.736 | 0.161 |
| 1401k | 0.00 | 20 | 0 | 0 | 0 | 2 | 0.000 | 0.000 | -6.018 | -5.982 | 0.036 |
| 1601k | 0.05 | 19 | 0 | 0 | 1 | 300 | 0.003 | 0.000 | -6.417 | -6.368 | 0.048 |
| 1801k | 0.00 | 20 | 0 | 0 | 0 | 3 | 0.000 | 0.000 | -7.080 | -7.040 | 0.040 |
| 2000k | 0.00 | 20 | 0 | 0 | 0 | 31 | 0.000 | 0.000 | -1.837 | -1.775 | 0.061 |

Totals over all evals (failed episodes by grounded operator): {"pick(hammer_1)": 1996, "go_to(sticks_1)": 9, "go_to(sticks_2)": 3, "go_to(sticks_3)": 2, "go_to(sticks_4)": 1}
refinedrop+dirP, all seeds and evals, failed episodes by operator: {"pick": 5936, "go_to": 2880}
