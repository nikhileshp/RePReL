# Learning on taxi, 3 passengers, 500000 steps

LARGO final vectors: drop: at(taxi,Location), dest(P,Location); pickup: at(P,Location), at(Q,Location), at(taxi,Location), delivered(Q), dest(Q,Location)

| condition | seed | final success | final return | steps to 0.9 success |
|---|---|---|---|---|
| largo_fixed | 3 | 1.00 | 83.8 | 120106 | | after 300000 steps on 4: start 1.00, end 1.00
| reprel_dfoci | 3 | 1.00 | 83.4 | 100244 | | after 300000 steps on 4: start 1.00, end 1.00
