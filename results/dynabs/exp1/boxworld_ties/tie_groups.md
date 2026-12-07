# Box World tie groups (diagnostic round: 1g, seed 3000, 100,000 steps)

See the docstring of `tie_groups.py` for the definitions.

## pick_key: 58,925 rows in scope

| target | suspects | buckets with two values | pairs differing in all | pairs differing in some (a split) |
|---|---|---|---|---|
| reward | at(K,Location), direction(K,Dir), neighbor(Dir,K), neighbor(Dir,Sensed) | 3038 | 922 | 2991 |
| reward | at(K,Location), neighbor(Dir,K), neighbor(Dir,Sensed) | 1095 | 205 | 1064 |
| reward | at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed) | 3499 | 1284 | 7623 |
| terminated | at(K,Location), direction(K,Dir), neighbor(Dir,K), neighbor(Dir,Sensed) | 3038 | 922 | 2991 |
| terminated | at(K,Location), neighbor(Dir,K), neighbor(Dir,Sensed) | 1095 | 205 | 1064 |
| terminated | at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed) | 3499 | 1284 | 7623 |

| variable | pairs differing in it alone | of them with different rewards |
|---|---|---|
| at(agent,Location) | 2718 | 0 |
| at(Lock,Location) | 4561 | 0 |
| color(Lock,Sensed) | 0 | 0 |
| open(Lock) | 0 | 0 |
| neighbor(Dir,Lock) | 0 | 0 |
| neighbor(Dir,Sensed) | 0 | 0 |
| direction(Lock,Dir) | 0 | 0 |
| agent-at(Sensed) | 0 | 0 |
| at(K,Location) | 1064 | 0 |
| color(K,Sensed) | 0 | 0 |
| inside(Lock,K) | 0 | 0 |
| locked(K) | 0 | 0 |
| own(K) | 0 | 0 |
| neighbor(Dir,K) | 0 | 0 |
| direction(K,Dir) | 0 | 0 |

Pairs with different rewards, by the number of variables they differ in: 3: 91, 4: 1,064, 5: 9,597, 6: 83,761, 7: 518,184, 8: 303,103, 9: 34,997, 10: 320,113, 11: 124,175

Sensor variables as functions of the position variables in the log: neighbor(Dir,Lock): yes; neighbor(Dir,Sensed): yes; direction(Lock,Dir): yes; agent-at(Sensed): yes; neighbor(Dir,K): yes; direction(K,Dir): yes

## unlock: 41,175 rows in scope

| target | suspects | buckets with two values | pairs differing in all | pairs differing in some (a split) |
|---|---|---|---|---|
| reward | at(Key,Location), at(L,Location), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed) | 2809 | 1849 | 49185 |
| reward | at(Key,Location), at(L,Location), neighbor(Dir,L), neighbor(Dir,Sensed) | 2762 | 2008 | 38858 |
| reward | at(agent,Location), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed) | 3632 | 999 | 18264 |
| reward | at(agent,Location), neighbor(Dir,L), neighbor(Dir,Sensed) | 2664 | 826 | 13646 |
| terminated | at(Key,Location), at(L,Location), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed) | 2809 | 1849 | 49185 |
| terminated | at(Key,Location), at(L,Location), neighbor(Dir,L), neighbor(Dir,Sensed) | 2762 | 2008 | 38858 |
| terminated | at(agent,Location), neighbor(Dir,Key), neighbor(Dir,L), neighbor(Dir,Sensed) | 3632 | 999 | 18264 |
| terminated | at(agent,Location), neighbor(Dir,L), neighbor(Dir,Sensed) | 2664 | 826 | 13646 |

| variable | pairs differing in it alone | of them with different rewards |
|---|---|---|
| at(agent,Location) | 4598 | 0 |
| at(Key,Location) | 4606 | 0 |
| color(Key,Sensed) | 0 | 0 |
| locked(Key) | 0 | 0 |
| own(Key) | 0 | 0 |
| neighbor(Dir,Key) | 0 | 0 |
| neighbor(Dir,Sensed) | 0 | 0 |
| direction(Key,Dir) | 0 | 0 |
| agent-at(Sensed) | 0 | 0 |
| at(L,Location) | 0 | 0 |
| color(L,Sensed) | 0 | 0 |
| inside(L,Key) | 0 | 0 |
| open(L) | 0 | 0 |
| neighbor(Dir,L) | 0 | 0 |
| direction(L,Dir) | 0 | 0 |

Pairs with different rewards, by the number of variables they differ in: 3: 30, 4: 309, 5: 2,665, 6: 18,937, 7: 167,739, 8: 399,043, 9: 159, 10: 4,188, 11: 51,163, 12: 108,817

Sensor variables as functions of the position variables in the log: neighbor(Dir,Key): yes; neighbor(Dir,Sensed): yes; direction(Key,Dir): yes; agent-at(Sensed): yes; neighbor(Dir,L): yes; direction(L,Dir): yes

