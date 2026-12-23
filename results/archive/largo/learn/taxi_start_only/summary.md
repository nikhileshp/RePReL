# Learning on taxi, 3 passengers, 500000 steps

LARGO final vectors: drop: at(taxi,Location), dest(P,Location); pickup: at(P,Location), at(Q,Location), at(taxi,Location), delivered(Q), dest(Q,Location)

| condition | seed | final success | final return | steps to 0.9 success | success, 4 passengers |
|---|---|---|---|---|---|
| largo_fixed | 0 | 1.00 | 83.8 | 120231 | 1.00 |
| largo_fixed | 1 | 1.00 | 83.3 | 120191 | 1.00 |
| largo_fixed | 2 | 1.00 | 83.7 | 120127 | 1.00 |
| largo_fixed | 3 | 1.00 | 83.4 | 100244 | 1.00 |
| largo_fixed | 4 | 1.00 | 83.2 | 120190 | 1.00 |
