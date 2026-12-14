# Learning on boxworld, 3000000 steps

LARGO final vectors: pick_key: at(K,Location), at(Lock,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed); unlock: at(Key,Location), at(L,Location), at(agent,Location), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed)

| condition | seed | final success | final return | steps to 0.9 success | success, 3 boxes |
|---|---|---|---|---|---|
| largo | 1 | 0.40 | -32.1 | - | 0.22 | unseen keys 99.3%
