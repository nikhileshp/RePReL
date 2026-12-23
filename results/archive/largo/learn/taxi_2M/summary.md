# Learning on taxi, 3 passengers, 2000000 steps

LARGO final vectors: drop: at(taxi,Location), dest(P,Location); pickup: at(P,Location), at(Q,Location), at(taxi,Location), delivered(Q), dest(Q,Location)

| condition | seed | final success | final return | steps to 0.9 success | success, 4 passengers |
|---|---|---|---|---|---|
| largo | 0 | 0.75 | -190.4 | - | 0.56 |
| largo | 1 | 0.50 | -333.7 | - | 0.58 |
| largo | 2 | 0.50 | -309.4 | - | 0.54 |
| largo | 3 | 0.70 | -238.3 | - | 0.60 |
