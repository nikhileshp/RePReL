# Learning on boxworld, 500000 steps

LARGO final vectors: pick_key: at(K,Location), at(Q,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed); unlock: at(Key,Location), at(agent,Location), neighbor(Dir,L)

| condition | seed | final success | final return | steps to 0.9 success | success, 3 boxes |
|---|---|---|---|---|---|
| largo_fixed | 3 | 0.85 | -4.5 | - | 0.52 |
| reprel_dfoci | 3 | 0.25 | -13.9 | - | 0.24 |
