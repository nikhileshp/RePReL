# Learning on taxi, 3 passengers, 500000 steps

LARGO final vectors: drop: at(taxi,Location), dest(P,Location); pickup: at(P,Location), at(Q,Location), at(taxi,Location), delivered(Q), dest(Q,Location)

| condition | seed | final success | final return | steps to 0.9 success | success, 4 passengers |
|---|---|---|---|---|---|
| largo_fixed | 1 | 1.00 | 83.8 | 100177 | 1.00 |
