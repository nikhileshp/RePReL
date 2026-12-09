# Edge recall of the learned final DBNs (1d) against the corrected D-FOCI

Rule `function` (provisional): D-FOCI `X -> R` (R_o) also counts as recovered when the learned parents of R include every learned parent of X' (see the script's docstring).

Option `--agent-position` (provisional): D-FOCI's `agent-at(X)` is read as `at(agent,X)`.

Script `scripts/dynabs_dfoci_recall.py` (definitions in its docstring). Taxi: 10 seeds (3000-3009) per passenger count; Office and Box World: 10 seeds.

## Median over seeds

| domain | pass. | operator | edges | D-FOCI edges | recall median [min, max] | extra median [min, max] | extra into D-FOCI targets median |
|---|---|---|---|---|---|---|---|
| taxi | p1 | pickup | with R/beta | 11 | 0.818 [0.818, 0.818] | 7 [7, 7] | 7 |
| taxi | p1 | pickup | without R/beta | 9 | 1.000 [1.000, 1.000] | 1 [1, 1] | 1 |
| taxi | p2 | pickup | with R/beta | 11 | 0.909 [0.909, 0.909] | 8 [8, 8] | 8 |
| taxi | p2 | pickup | without R/beta | 9 | 0.889 [0.889, 0.889] | 0 [0, 0] | 0 |
| taxi | p3 | pickup | with R/beta | 11 | 0.909 [0.909, 0.909] | 8 [8, 8] | 8 |
| taxi | p3 | pickup | without R/beta | 9 | 0.889 [0.889, 0.889] | 0 [0, 0] | 0 |
| taxi | p1 | drop | with R/beta | 9 | 0.667 [0.667, 0.667] | 15 [15, 15] | 6 |
| taxi | p1 | drop | without R/beta | 7 | 0.857 [0.857, 0.857] | 9 [9, 9] | 0 |
| taxi | p2 | drop | with R/beta | 9 | 0.667 [0.667, 0.667] | 15 [15, 15] | 6 |
| taxi | p2 | drop | without R/beta | 7 | 0.857 [0.857, 0.857] | 9 [9, 9] | 0 |
| taxi | p3 | drop | with R/beta | 9 | 0.667 [0.667, 0.667] | 15 [15, 15] | 6 |
| taxi | p3 | drop | without R/beta | 7 | 0.857 [0.857, 0.857] | 9 [9, 9] | 0 |
| office | - | pickup | with R/beta | 8 | 0.750 [0.750, 0.750] | 6 [6, 6] | 6 |
| office | - | pickup | without R/beta | 6 | 1.000 [1.000, 1.000] | 0 [0, 0] | 0 |
| office | - | deliver | with R/beta | 9 | 0.667 [0.667, 0.667] | 11 [11, 11] | 7 |
| office | - | deliver | without R/beta | 7 | 0.857 [0.857, 0.857] | 5 [5, 5] | 1 |
| boxworld | - | pick_key | with R/beta | 9 | 0.333 [0.333, 0.444] | 12 [12, 17] | 7 |
| boxworld | - | pick_key | without R/beta | 7 | 0.429 [0.429, 0.571] | 8 [8, 11] | 3 |
| boxworld | - | unlock | with R/beta | 9 | 0.222 [0.222, 0.222] | 23 [23, 28] | 10 |
| boxworld | - | unlock | without R/beta | 7 | 0.286 [0.286, 0.286] | 18 [18, 21] | 5 |

## Per run

| domain | pass. | operator | seed | recall (R/beta) | extra | recall (no R/beta) | extra | missing D-FOCI edges (with R/beta) |
|---|---|---|---|---|---|---|---|---|
| taxi | p1 | pickup | 3000 | 9/11 = 0.818 | 7 | 9/9 = 1.000 | 1 | in(P,taxi) -> R; in(P,taxi) -> beta |
| taxi | p1 | pickup | 3001 | 9/11 = 0.818 | 7 | 9/9 = 1.000 | 1 | in(P,taxi) -> R; in(P,taxi) -> beta |
| taxi | p1 | pickup | 3002 | 9/11 = 0.818 | 7 | 9/9 = 1.000 | 1 | in(P,taxi) -> R; in(P,taxi) -> beta |
| taxi | p1 | pickup | 3003 | 9/11 = 0.818 | 7 | 9/9 = 1.000 | 1 | in(P,taxi) -> R; in(P,taxi) -> beta |
| taxi | p1 | pickup | 3004 | 9/11 = 0.818 | 7 | 9/9 = 1.000 | 1 | in(P,taxi) -> R; in(P,taxi) -> beta |
| taxi | p1 | pickup | 3005 | 9/11 = 0.818 | 7 | 9/9 = 1.000 | 1 | in(P,taxi) -> R; in(P,taxi) -> beta |
| taxi | p1 | pickup | 3006 | 9/11 = 0.818 | 7 | 9/9 = 1.000 | 1 | in(P,taxi) -> R; in(P,taxi) -> beta |
| taxi | p1 | pickup | 3007 | 9/11 = 0.818 | 7 | 9/9 = 1.000 | 1 | in(P,taxi) -> R; in(P,taxi) -> beta |
| taxi | p1 | pickup | 3008 | 9/11 = 0.818 | 7 | 9/9 = 1.000 | 1 | in(P,taxi) -> R; in(P,taxi) -> beta |
| taxi | p1 | pickup | 3009 | 9/11 = 0.818 | 7 | 9/9 = 1.000 | 1 | in(P,taxi) -> R; in(P,taxi) -> beta |
| taxi | p2 | pickup | 3000 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3001 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3002 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3003 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3004 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3005 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3006 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3007 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3008 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3009 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3000 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3001 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3002 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3003 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3004 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3005 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3006 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3007 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3008 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3009 | 10/11 = 0.909 | 8 | 8/9 = 0.889 | 0 | in(P,taxi) -> in(P,taxi) |
| taxi | p1 | drop | 3000 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p1 | drop | 3001 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p1 | drop | 3002 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p1 | drop | 3003 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p1 | drop | 3004 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p1 | drop | 3005 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p1 | drop | 3006 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p1 | drop | 3007 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p1 | drop | 3008 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p1 | drop | 3009 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p2 | drop | 3000 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p2 | drop | 3001 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p2 | drop | 3002 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p2 | drop | 3003 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p2 | drop | 3004 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p2 | drop | 3005 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p2 | drop | 3006 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p2 | drop | 3007 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p2 | drop | 3008 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p2 | drop | 3009 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p3 | drop | 3000 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p3 | drop | 3001 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p3 | drop | 3002 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p3 | drop | 3003 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p3 | drop | 3004 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p3 | drop | 3005 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p3 | drop | 3006 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p3 | drop | 3007 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p3 | drop | 3008 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| taxi | p3 | drop | 3009 | 6/9 = 0.667 | 15 | 6/7 = 0.857 | 9 | delivered(P) -> R; delivered(P) -> beta; delivered(P) -> delivered(P) |
| office | - | pickup | 3000 | 6/8 = 0.750 | 6 | 6/6 = 1.000 | 0 | with(X) -> R; with(X) -> beta |
| office | - | pickup | 3001 | 6/8 = 0.750 | 6 | 6/6 = 1.000 | 0 | with(X) -> R; with(X) -> beta |
| office | - | pickup | 3002 | 6/8 = 0.750 | 6 | 6/6 = 1.000 | 0 | with(X) -> R; with(X) -> beta |
| office | - | pickup | 3003 | 6/8 = 0.750 | 6 | 6/6 = 1.000 | 0 | with(X) -> R; with(X) -> beta |
| office | - | pickup | 3004 | 6/8 = 0.750 | 6 | 6/6 = 1.000 | 0 | with(X) -> R; with(X) -> beta |
| office | - | pickup | 3005 | 6/8 = 0.750 | 6 | 6/6 = 1.000 | 0 | with(X) -> R; with(X) -> beta |
| office | - | pickup | 3006 | 6/8 = 0.750 | 6 | 6/6 = 1.000 | 0 | with(X) -> R; with(X) -> beta |
| office | - | pickup | 3007 | 6/8 = 0.750 | 6 | 6/6 = 1.000 | 0 | with(X) -> R; with(X) -> beta |
| office | - | pickup | 3008 | 6/8 = 0.750 | 6 | 6/6 = 1.000 | 0 | with(X) -> R; with(X) -> beta |
| office | - | pickup | 3009 | 6/8 = 0.750 | 6 | 6/6 = 1.000 | 0 | with(X) -> R; with(X) -> beta |
| office | - | deliver | 3000 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 5 | delivered(X) -> R; delivered(X) -> beta; delivered(X) -> delivered(X) |
| office | - | deliver | 3001 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 5 | delivered(X) -> R; delivered(X) -> beta; delivered(X) -> delivered(X) |
| office | - | deliver | 3002 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 5 | delivered(X) -> R; delivered(X) -> beta; delivered(X) -> delivered(X) |
| office | - | deliver | 3003 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 5 | delivered(X) -> R; delivered(X) -> beta; delivered(X) -> delivered(X) |
| office | - | deliver | 3004 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 5 | delivered(X) -> R; delivered(X) -> beta; delivered(X) -> delivered(X) |
| office | - | deliver | 3005 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 5 | delivered(X) -> R; delivered(X) -> beta; delivered(X) -> delivered(X) |
| office | - | deliver | 3006 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 5 | delivered(X) -> R; delivered(X) -> beta; delivered(X) -> delivered(X) |
| office | - | deliver | 3007 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 5 | delivered(X) -> R; delivered(X) -> beta; delivered(X) -> delivered(X) |
| office | - | deliver | 3008 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 5 | delivered(X) -> R; delivered(X) -> beta; delivered(X) -> delivered(X) |
| office | - | deliver | 3009 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 5 | delivered(X) -> R; delivered(X) -> beta; delivered(X) -> delivered(X) |
| boxworld | - | pick_key | 3000 | 4/9 = 0.444 | 17 | 4/7 = 0.571 | 11 | a -> at(agent,L1); at(agent,L1) -> own(K); neighbor(Dir,C) -> at(agent,L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3001 | 3/9 = 0.333 | 12 | 3/7 = 0.429 | 8 | a -> at(agent,L1); at(agent,L1) -> own(K); direction(K,Dir2) -> own(K); neighbor(Dir,C) -> at(agent,L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3002 | 3/9 = 0.333 | 12 | 3/7 = 0.429 | 8 | a -> at(agent,L1); at(agent,L1) -> own(K); direction(K,Dir2) -> own(K); neighbor(Dir,C) -> at(agent,L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3003 | 3/9 = 0.333 | 12 | 3/7 = 0.429 | 8 | a -> at(agent,L1); at(agent,L1) -> own(K); direction(K,Dir2) -> own(K); neighbor(Dir,C) -> at(agent,L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3004 | 3/9 = 0.333 | 12 | 3/7 = 0.429 | 8 | a -> at(agent,L1); at(agent,L1) -> own(K); direction(K,Dir2) -> own(K); neighbor(Dir,C) -> at(agent,L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3005 | 3/9 = 0.333 | 12 | 3/7 = 0.429 | 8 | a -> at(agent,L1); at(agent,L1) -> own(K); direction(K,Dir2) -> own(K); neighbor(Dir,C) -> at(agent,L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3006 | 3/9 = 0.333 | 12 | 3/7 = 0.429 | 8 | a -> at(agent,L1); at(agent,L1) -> own(K); direction(K,Dir2) -> own(K); neighbor(Dir,C) -> at(agent,L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3007 | 3/9 = 0.333 | 12 | 3/7 = 0.429 | 8 | a -> at(agent,L1); at(agent,L1) -> own(K); direction(K,Dir2) -> own(K); neighbor(Dir,C) -> at(agent,L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3008 | 3/9 = 0.333 | 12 | 3/7 = 0.429 | 8 | a -> at(agent,L1); at(agent,L1) -> own(K); direction(K,Dir2) -> own(K); neighbor(Dir,C) -> at(agent,L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3009 | 4/9 = 0.444 | 17 | 4/7 = 0.571 | 11 | a -> at(agent,L1); at(agent,L1) -> own(K); neighbor(Dir,C) -> at(agent,L1); own(K) -> R; own(K) -> beta |
| boxworld | - | unlock | 3000 | 2/9 = 0.222 | 23 | 2/7 = 0.286 | 18 | a -> at(agent,L1); at(agent,L1) -> open(L); direction(L,Dir2) -> open(L); neighbor(Dir,C) -> at(agent,L1); open(L) -> R; open(L) -> beta; open(L) -> open(L) |
| boxworld | - | unlock | 3001 | 2/9 = 0.222 | 23 | 2/7 = 0.286 | 18 | a -> at(agent,L1); at(agent,L1) -> open(L); direction(L,Dir2) -> open(L); neighbor(Dir,C) -> at(agent,L1); open(L) -> R; open(L) -> beta; open(L) -> open(L) |
| boxworld | - | unlock | 3002 | 2/9 = 0.222 | 23 | 2/7 = 0.286 | 18 | a -> at(agent,L1); at(agent,L1) -> open(L); direction(L,Dir2) -> open(L); neighbor(Dir,C) -> at(agent,L1); open(L) -> R; open(L) -> beta; open(L) -> open(L) |
| boxworld | - | unlock | 3003 | 2/9 = 0.222 | 28 | 2/7 = 0.286 | 21 | a -> at(agent,L1); at(agent,L1) -> open(L); direction(L,Dir2) -> open(L); neighbor(Dir,C) -> at(agent,L1); open(L) -> R; open(L) -> beta; open(L) -> open(L) |
| boxworld | - | unlock | 3004 | 2/9 = 0.222 | 28 | 2/7 = 0.286 | 21 | a -> at(agent,L1); at(agent,L1) -> open(L); direction(L,Dir2) -> open(L); neighbor(Dir,C) -> at(agent,L1); open(L) -> R; open(L) -> beta; open(L) -> open(L) |
| boxworld | - | unlock | 3005 | 2/9 = 0.222 | 23 | 2/7 = 0.286 | 18 | a -> at(agent,L1); at(agent,L1) -> open(L); direction(L,Dir2) -> open(L); neighbor(Dir,C) -> at(agent,L1); open(L) -> R; open(L) -> beta; open(L) -> open(L) |
| boxworld | - | unlock | 3006 | 2/9 = 0.222 | 23 | 2/7 = 0.286 | 18 | a -> at(agent,L1); at(agent,L1) -> open(L); direction(L,Dir2) -> open(L); neighbor(Dir,C) -> at(agent,L1); open(L) -> R; open(L) -> beta; open(L) -> open(L) |
| boxworld | - | unlock | 3007 | 2/9 = 0.222 | 23 | 2/7 = 0.286 | 18 | a -> at(agent,L1); at(agent,L1) -> open(L); direction(L,Dir2) -> open(L); neighbor(Dir,C) -> at(agent,L1); open(L) -> R; open(L) -> beta; open(L) -> open(L) |
| boxworld | - | unlock | 3008 | 2/9 = 0.222 | 23 | 2/7 = 0.286 | 18 | a -> at(agent,L1); at(agent,L1) -> open(L); direction(L,Dir2) -> open(L); neighbor(Dir,C) -> at(agent,L1); open(L) -> R; open(L) -> beta; open(L) -> open(L) |
| boxworld | - | unlock | 3009 | 2/9 = 0.222 | 23 | 2/7 = 0.286 | 18 | a -> at(agent,L1); at(agent,L1) -> open(L); direction(L,Dir2) -> open(L); neighbor(Dir,C) -> at(agent,L1); open(L) -> R; open(L) -> beta; open(L) -> open(L) |

## Per D-FOCI edge: runs that recover it

| domain | pass. | operator | edge | source | runs |
|---|---|---|---|---|---|
| taxi | p1 | pickup | `a -> at(P,L)` | added: at(P,L)' dynamics | 10/10 |
| taxi | p1 | pickup | `a -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p1 | pickup | `a -> in(P,taxi)` | added: action -> target | 10/10 |
| taxi | p1 | pickup | `at(P,L) -> at(P,L)` | added: at(P,L)' dynamics | 10/10 |
| taxi | p1 | pickup | `at(P,L) -> in(P,taxi)` | operator statement | 10/10 |
| taxi | p1 | pickup | `at(taxi,L1) -> at(P,L)` | added: at(P,L)' dynamics | 10/10 |
| taxi | p1 | pickup | `at(taxi,L1) -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p1 | pickup | `at(taxi,L1) -> in(P,taxi)` | operator statement | 10/10 |
| taxi | p1 | pickup | `in(P,taxi) -> R` | operator reward R_o | 0/10 |
| taxi | p1 | pickup | `in(P,taxi) -> beta` | operator termination | 0/10 |
| taxi | p1 | pickup | `in(P,taxi) -> in(P,taxi)` | operator statement | 10/10 |
| taxi | p2 | pickup | `a -> at(P,L)` | added: at(P,L)' dynamics | 10/10 |
| taxi | p2 | pickup | `a -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p2 | pickup | `a -> in(P,taxi)` | added: action -> target | 10/10 |
| taxi | p2 | pickup | `at(P,L) -> at(P,L)` | added: at(P,L)' dynamics | 10/10 |
| taxi | p2 | pickup | `at(P,L) -> in(P,taxi)` | operator statement | 10/10 |
| taxi | p2 | pickup | `at(taxi,L1) -> at(P,L)` | added: at(P,L)' dynamics | 10/10 |
| taxi | p2 | pickup | `at(taxi,L1) -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p2 | pickup | `at(taxi,L1) -> in(P,taxi)` | operator statement | 10/10 |
| taxi | p2 | pickup | `in(P,taxi) -> R` | operator reward R_o | 10/10 |
| taxi | p2 | pickup | `in(P,taxi) -> beta` | operator termination | 10/10 |
| taxi | p2 | pickup | `in(P,taxi) -> in(P,taxi)` | operator statement | 0/10 |
| taxi | p3 | pickup | `a -> at(P,L)` | added: at(P,L)' dynamics | 10/10 |
| taxi | p3 | pickup | `a -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p3 | pickup | `a -> in(P,taxi)` | added: action -> target | 10/10 |
| taxi | p3 | pickup | `at(P,L) -> at(P,L)` | added: at(P,L)' dynamics | 10/10 |
| taxi | p3 | pickup | `at(P,L) -> in(P,taxi)` | operator statement | 10/10 |
| taxi | p3 | pickup | `at(taxi,L1) -> at(P,L)` | added: at(P,L)' dynamics | 10/10 |
| taxi | p3 | pickup | `at(taxi,L1) -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p3 | pickup | `at(taxi,L1) -> in(P,taxi)` | operator statement | 10/10 |
| taxi | p3 | pickup | `in(P,taxi) -> R` | operator reward R_o | 10/10 |
| taxi | p3 | pickup | `in(P,taxi) -> beta` | operator termination | 10/10 |
| taxi | p3 | pickup | `in(P,taxi) -> in(P,taxi)` | operator statement | 0/10 |
| taxi | p1 | drop | `a -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p1 | drop | `a -> delivered(P)` | added: action -> target | 10/10 |
| taxi | p1 | drop | `at(taxi,L1) -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p1 | drop | `at(taxi,L1) -> delivered(P)` | operator statement | 10/10 |
| taxi | p1 | drop | `delivered(P) -> R` | operator reward R_o | 0/10 |
| taxi | p1 | drop | `delivered(P) -> beta` | operator termination | 0/10 |
| taxi | p1 | drop | `delivered(P) -> delivered(P)` | operator statement | 0/10 |
| taxi | p1 | drop | `dest(P,L) -> delivered(P)` | operator statement | 10/10 |
| taxi | p1 | drop | `in(P,taxi) -> delivered(P)` | operator statement | 10/10 |
| taxi | p2 | drop | `a -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p2 | drop | `a -> delivered(P)` | added: action -> target | 10/10 |
| taxi | p2 | drop | `at(taxi,L1) -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p2 | drop | `at(taxi,L1) -> delivered(P)` | operator statement | 10/10 |
| taxi | p2 | drop | `delivered(P) -> R` | operator reward R_o | 0/10 |
| taxi | p2 | drop | `delivered(P) -> beta` | operator termination | 0/10 |
| taxi | p2 | drop | `delivered(P) -> delivered(P)` | operator statement | 0/10 |
| taxi | p2 | drop | `dest(P,L) -> delivered(P)` | operator statement | 10/10 |
| taxi | p2 | drop | `in(P,taxi) -> delivered(P)` | operator statement | 10/10 |
| taxi | p3 | drop | `a -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p3 | drop | `a -> delivered(P)` | added: action -> target | 10/10 |
| taxi | p3 | drop | `at(taxi,L1) -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p3 | drop | `at(taxi,L1) -> delivered(P)` | operator statement | 10/10 |
| taxi | p3 | drop | `delivered(P) -> R` | operator reward R_o | 0/10 |
| taxi | p3 | drop | `delivered(P) -> beta` | operator termination | 0/10 |
| taxi | p3 | drop | `delivered(P) -> delivered(P)` | operator statement | 0/10 |
| taxi | p3 | drop | `dest(P,L) -> delivered(P)` | operator statement | 10/10 |
| taxi | p3 | drop | `in(P,taxi) -> delivered(P)` | operator statement | 10/10 |
| office | - | pickup | `a -> at(agent,L2)` | movement statement | 10/10 |
| office | - | pickup | `a -> with(X)` | added: action -> target | 10/10 |
| office | - | pickup | `at(X,L) -> with(X)` | operator statement | 10/10 |
| office | - | pickup | `at(agent,L1) -> at(agent,L2)` | movement statement | 10/10 |
| office | - | pickup | `at(agent,L1) -> with(X)` | operator statement | 10/10 |
| office | - | pickup | `with(X) -> R` | operator reward R_o | 0/10 |
| office | - | pickup | `with(X) -> beta` | operator termination | 0/10 |
| office | - | pickup | `with(X) -> with(X)` | operator statement | 10/10 |
| office | - | deliver | `a -> at(agent,L2)` | movement statement | 10/10 |
| office | - | deliver | `a -> delivered(X)` | added: action -> target | 10/10 |
| office | - | deliver | `at(agent,L1) -> at(agent,L2)` | movement statement | 10/10 |
| office | - | deliver | `at(agent,L1) -> delivered(X)` | operator statement | 10/10 |
| office | - | deliver | `delivered(X) -> R` | operator reward R_o | 0/10 |
| office | - | deliver | `delivered(X) -> beta` | operator termination | 0/10 |
| office | - | deliver | `delivered(X) -> delivered(X)` | operator statement | 0/10 |
| office | - | deliver | `office(L) -> delivered(X)` | operator statement | 10/10 |
| office | - | deliver | `with(X) -> delivered(X)` | operator statement | 10/10 |
| boxworld | - | pick_key | `a -> at(agent,L1)` | movement statement | 0/10 |
| boxworld | - | pick_key | `a -> own(K)` | added: action -> target | 10/10 |
| boxworld | - | pick_key | `at(agent,L1) -> own(K)` | operator statement | 0/10 |
| boxworld | - | pick_key | `at(agent,L2) -> at(agent,L1)` | movement statement | 10/10 |
| boxworld | - | pick_key | `direction(K,Dir2) -> own(K)` | operator statement | 2/10 |
| boxworld | - | pick_key | `neighbor(Dir,C) -> at(agent,L1)` | movement statement | 0/10 |
| boxworld | - | pick_key | `own(K) -> R` | operator reward R_o | 0/10 |
| boxworld | - | pick_key | `own(K) -> beta` | operator termination | 0/10 |
| boxworld | - | pick_key | `own(K) -> own(K)` | operator statement | 10/10 |
| boxworld | - | unlock | `a -> at(agent,L1)` | movement statement | 0/10 |
| boxworld | - | unlock | `a -> open(L)` | added: action -> target | 10/10 |
| boxworld | - | unlock | `at(agent,L1) -> open(L)` | operator statement | 0/10 |
| boxworld | - | unlock | `at(agent,L2) -> at(agent,L1)` | movement statement | 10/10 |
| boxworld | - | unlock | `direction(L,Dir2) -> open(L)` | operator statement | 0/10 |
| boxworld | - | unlock | `neighbor(Dir,C) -> at(agent,L1)` | movement statement | 0/10 |
| boxworld | - | unlock | `open(L) -> R` | operator reward R_o | 0/10 |
| boxworld | - | unlock | `open(L) -> beta` | operator termination | 0/10 |
| boxworld | - | unlock | `open(L) -> open(L)` | operator statement | 0/10 |

## Representative run per figure panel

Runs at the lower-median recall (with R/beta); of those, the one closest to the majority edge and kept sets (symmetric difference), then the lowest seed.

- taxi pickup (p1): seed 3000, recall 0.818 (median 0.818, lower median 0.818, runs at it [3000, 3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008, 3009]), distance to majority 0, extra 7; kept ['at(P,Location)', 'at(taxi,Location)']
  - figure draws seed 3001: at the lower median True
- office pickup (-): seed 3000, recall 0.750 (median 0.750, lower median 0.750, runs at it [3000, 3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008, 3009]), distance to majority 0, extra 6; kept ['at(X,Location)', 'at(agent,Location)']
  - figure draws seed 3002: at the lower median True
- boxworld pick_key (-): seed 3001, recall 0.333 (median 0.333, lower median 0.333, runs at it [3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008]), distance to majority 0, extra 12; kept ['at(K,Location)', 'at(agent,Location)', 'neighbor(Dir,K)']
  - figure draws seed 3002: at the lower median True
