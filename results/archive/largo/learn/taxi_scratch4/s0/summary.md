# Learning on taxi, 4 passengers, 300000 steps

LARGO final vectors: drop: at(taxi,Location), dest(P,Location); pickup: at(P,Location), at(Q,Location), at(taxi,Location), delivered(Q), dest(Q,Location)

| condition | seed | final success | final return | steps to 0.9 success |
|---|---|---|---|---|
| largo_fixed | 0 | 1.00 | 111.4 | 120154 |
| reprel_dfoci | 0 | 1.00 | 111.4 | 120222 |
