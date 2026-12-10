# Ours against the replay-control baselines

Script: `scripts/dynabs_replay_compare.py` (stored records only).

## Part 2. Box World: Ours' final abstraction against D-FOCI's, same rows

Rows: Ours' final training (all rows). Median [min–max] over seeds. Conflict = a (phi(s), action) group whose rows disagree on the reward, the ending or phi(s').

| operator | abstraction | variables (seed 3000) | abstract states | groups | rows per group | groups in conflict: reward / ending / phi(s') / any | share of rows in a conflicting group |
|---|---|---|---|---|---|---|---|
| pick_key | Ours | at(K,Location) at(agent,Location) neighbor(Dir,K) | 1256 [1251–1258] | 4225 [4133–4268] | 10.6 [10.4–10.8] | 0 [0–0] / 0 [0–0] / 618 [583–651] / 618 [583–651] | 0.230 [0.216–0.239] |
| pick_key | D-FOCI | neighbor(Dir,Sensed) neighbor(Dir,K) neighbor(Dir,Lock) agent-at(Sensed) direction(K,Dir) own(K) +neighbor(Dir,Q) | 734 [702–762] | 2040 [1954–2131] | 22.1 [21.0–22.8] | 0 [0–0] / 0 [0–0] / 768 [713–783] / 768 [713–783] | 0.576 [0.573–0.581] |
| unlock | Ours | at(L,Location) at(agent,Location) direction(L,Dir) neighbor(Dir,L) | 1016 [1013–1020] | 3791 [3724–3816] | 14.6 [14.3–14.8] | 0 [0–0] / 0 [0–0] / 299 [279–318] / 299 [279–318] | 0.134 [0.124–0.150] |
| unlock | D-FOCI | neighbor(Dir,Sensed) neighbor(Dir,Key) neighbor(Dir,L) agent-at(Sensed) direction(L,Dir) open(L) +neighbor(Dir,Q) | 304 [299–310] | 1006 [986–1036] | 55.0 [54.0–55.8] | 0 [0–0] / 0 [0–0] / 420 [398–425] / 420 [398–425] | 0.766 [0.761–0.778] |

Ours' kept sets over the 10 seeds:

- pick_key: `at(K,Location) at(agent,Location) direction(K,Dir) neighbor(Dir,K)` in 2/10
- pick_key: `at(K,Location) at(agent,Location) neighbor(Dir,K)` in 8/10
- unlock: `at(L,Location) at(agent,Location) direction(L,Dir) neighbor(Dir,L)` in 4/10
- unlock: `at(L,Location) at(agent,Location) neighbor(Dir,L)` in 6/10
