# Learning on boxworld, 500000 steps

LARGO final vectors: pick_key: at(K,Location), at(Q,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed); unlock: at(Key,Location), at(agent,Location), neighbor(Dir,L)

| condition | seed | final success | final return | steps to 0.9 success |
|---|---|---|---|---|
| largo_fixed | 2 | 0.85 | -4.0 | - | | after 300000 steps on 3: start 0.45, end 0.30
| reprel_dfoci | 2 | 0.55 | -11.0 | - | | after 300000 steps on 3: start 0.45, end 0.30
