# Learning on taxi, 3 passengers, 500000 steps

LARGO final vectors: drop: at(taxi,Location), dest(P,Location); pickup: at(P,Location), at(Q,Location), at(taxi,Location), delivered(Q), dest(Q,Location)

| condition | seed | final success | final return | steps to 0.9 success | success, 4 passengers |
|---|---|---|---|---|---|
| largo | 0 | 0.00 | -768.1 | - | 0.26 |
| largo | 1 | 0.00 | -653.1 | - | 0.28 |
| largo | 2 | 0.00 | -660.1 | - | 0.40 |
| largo | 3 | 0.05 | -573.6 | - | 0.36 |
| largo | 4 | 0.05 | -686.5 | - | 0.26 |
| reprel_dfoci | 0 | 1.00 | 83.8 | 120231 | 1.00 |
| reprel_dfoci | 1 | 1.00 | 83.3 | 120191 | 1.00 |
| reprel_dfoci | 2 | 1.00 | 83.7 | 120127 | 1.00 |
| reprel_dfoci | 3 | 1.00 | 83.4 | 100244 | 1.00 |
| reprel_dfoci | 4 | 1.00 | 83.2 | 120190 | 1.00 |
| reprel_none | 0 | 0.00 | -486.3 | - | 0.00 |
| reprel_none | 1 | 0.00 | -455.3 | - | 0.00 |
| reprel_none | 2 | 0.00 | -546.5 | - | 0.02 |
| reprel_none | 3 | 0.00 | -489.2 | - | 0.00 |
| reprel_none | 4 | 0.00 | -543.2 | - | 0.00 |
