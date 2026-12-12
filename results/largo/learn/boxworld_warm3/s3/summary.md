# Learning on boxworld, 500000 steps

LARGO final vectors: pick_key: at(K,Location), at(Q,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed); unlock: at(Key,Location), at(agent,Location), neighbor(Dir,L)

| condition | seed | final success | final return | steps to 0.9 success |
|---|---|---|---|---|
| largo_fixed | 3 | 0.85 | -4.5 | - | | after 300000 steps on 3: start 0.50, end 0.50
| reprel_dfoci | 3 | 0.25 | -13.9 | - | | after 300000 steps on 3: start 0.05, end 0.30
