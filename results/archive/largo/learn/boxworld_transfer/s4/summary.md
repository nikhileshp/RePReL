# Learning on boxworld, 500000 steps

LARGO final vectors: pick_key: at(K,Location), at(Q,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed); unlock: at(Key,Location), at(agent,Location), neighbor(Dir,L)

| condition | seed | final success | final return | steps to 0.9 success | success, 3 boxes |
|---|---|---|---|---|---|
| largo_fixed | 4 | 0.80 | -2.1 | 260025 | 0.48 |
| reprel_dfoci | 4 | 0.50 | -8.3 | - | 0.58 |
