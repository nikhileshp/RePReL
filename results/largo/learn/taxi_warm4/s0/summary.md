# Learning on taxi, 3 passengers, 500000 steps

LARGO final vectors: drop: at(taxi,Location), dest(P,Location); pickup: at(P,Location), at(Q,Location), at(taxi,Location), delivered(Q), dest(Q,Location)

| condition | seed | final success | final return | steps to 0.9 success |
|---|---|---|---|---|
| largo_fixed | 0 | 1.00 | 83.5 | 120061 | | after 300000 steps on 4: start 1.00, end 1.00
| reprel_dfoci | 0 | 1.00 | 83.8 | 120231 | | after 300000 steps on 4: start 1.00, end 1.00
