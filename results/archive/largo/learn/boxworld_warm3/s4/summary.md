# Learning on boxworld, 500000 steps

LARGO final vectors: pick_key: at(K,Location), at(Q,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed); unlock: at(Key,Location), at(agent,Location), neighbor(Dir,L)

| condition | seed | final success | final return | steps to 0.9 success |
|---|---|---|---|---|
| largo_fixed | 4 | 0.80 | -2.1 | 260025 | | after 300000 steps on 3: start 0.55, end 0.60
| reprel_dfoci | 4 | 0.50 | -8.3 | - | | after 300000 steps on 3: start 0.55, end 0.10
