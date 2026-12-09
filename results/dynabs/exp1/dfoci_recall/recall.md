# Edge recall of the learned final DBNs (1d) against the corrected D-FOCI

Script `scripts/dynabs_dfoci_recall.py` (definitions in its docstring). Taxi: 10 seeds (3000-3009) per passenger count; Office and Box World: 10 seeds.

## Median over seeds

| domain | pass. | operator | edges | D-FOCI edges | recall median [min, max] | extra median [min, max] | extra into D-FOCI targets median |
|---|---|---|---|---|---|---|---|
| taxi | p1 | pickup | with R/beta | 11 | 0.727 [0.727, 0.727] | 9 [7, 9] | 5 |
| taxi | p1 | pickup | without R/beta | 9 | 0.889 [0.889, 0.889] | 4 [2, 4] | 0 |
| taxi | p2 | pickup | with R/beta | 11 | 0.727 [0.727, 0.727] | 9 [8, 9] | 5 |
| taxi | p2 | pickup | without R/beta | 9 | 0.889 [0.889, 0.889] | 4 [3, 4] | 0 |
| taxi | p3 | pickup | with R/beta | 11 | 0.727 [0.727, 0.727] | 9 [8, 9] | 5 |
| taxi | p3 | pickup | without R/beta | 9 | 0.889 [0.889, 0.889] | 4 [3, 4] | 0 |
| taxi | p1 | drop | with R/beta | 9 | 0.667 [0.667, 0.667] | 11 [11, 11] | 5 |
| taxi | p1 | drop | without R/beta | 7 | 0.857 [0.857, 0.857] | 6 [6, 6] | 0 |
| taxi | p2 | drop | with R/beta | 9 | 0.667 [0.667, 0.667] | 11 [11, 11] | 5 |
| taxi | p2 | drop | without R/beta | 7 | 0.857 [0.857, 0.857] | 6 [6, 6] | 0 |
| taxi | p3 | drop | with R/beta | 9 | 0.667 [0.667, 0.667] | 11 [11, 11] | 5 |
| taxi | p3 | drop | without R/beta | 7 | 0.857 [0.857, 0.857] | 6 [6, 6] | 0 |
| office | - | pickup | with R/beta | 8 | 0.750 [0.750, 0.875] | 6 [3, 6] | 4 |
| office | - | pickup | without R/beta | 6 | 0.833 [0.833, 0.833] | 2 [0, 3] | 0 |
| office | - | deliver | with R/beta | 9 | 0.667 [0.667, 0.778] | 7 [6, 7] | 3 |
| office | - | deliver | without R/beta | 7 | 0.857 [0.857, 1.000] | 5 [3, 5] | 1 |
| boxworld | - | pick_key | with R/beta | 9 | 0.278 [0.222, 0.444] | 23 [19, 29] | 6 |
| boxworld | - | pick_key | without R/beta | 7 | 0.357 [0.286, 0.571] | 20 [16, 24] | 3 |
| boxworld | - | unlock | with R/beta | 9 | 0.333 [0.222, 0.444] | 28 [24, 35] | 7 |
| boxworld | - | unlock | without R/beta | 7 | 0.429 [0.286, 0.571] | 23.5 [21, 29] | 3 |

## Per run

| domain | pass. | operator | seed | recall (R/beta) | extra | recall (no R/beta) | extra | missing D-FOCI edges (with R/beta) |
|---|---|---|---|---|---|---|---|---|
| taxi | p1 | pickup | 3000 | 8/11 = 0.727 | 7 | 8/9 = 0.889 | 2 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p1 | pickup | 3001 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p1 | pickup | 3002 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p1 | pickup | 3003 | 8/11 = 0.727 | 7 | 8/9 = 0.889 | 2 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p1 | pickup | 3004 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p1 | pickup | 3005 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p1 | pickup | 3006 | 8/11 = 0.727 | 7 | 8/9 = 0.889 | 2 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p1 | pickup | 3007 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p1 | pickup | 3008 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p1 | pickup | 3009 | 8/11 = 0.727 | 7 | 8/9 = 0.889 | 2 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3000 | 8/11 = 0.727 | 8 | 8/9 = 0.889 | 3 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3001 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3002 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3003 | 8/11 = 0.727 | 8 | 8/9 = 0.889 | 3 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3004 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3005 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3006 | 8/11 = 0.727 | 8 | 8/9 = 0.889 | 3 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3007 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3008 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p2 | pickup | 3009 | 8/11 = 0.727 | 8 | 8/9 = 0.889 | 3 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3000 | 8/11 = 0.727 | 8 | 8/9 = 0.889 | 3 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3001 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3002 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3003 | 8/11 = 0.727 | 8 | 8/9 = 0.889 | 3 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3004 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3005 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3006 | 8/11 = 0.727 | 8 | 8/9 = 0.889 | 3 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3007 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3008 | 8/11 = 0.727 | 9 | 8/9 = 0.889 | 4 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p3 | pickup | 3009 | 8/11 = 0.727 | 8 | 8/9 = 0.889 | 3 | in(P,taxi) -> R; in(P,taxi) -> beta; in(P,taxi) -> in(P,taxi) |
| taxi | p1 | drop | 3000 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p1 | drop | 3001 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p1 | drop | 3002 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p1 | drop | 3003 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p1 | drop | 3004 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p1 | drop | 3005 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p1 | drop | 3006 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p1 | drop | 3007 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p1 | drop | 3008 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p1 | drop | 3009 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p2 | drop | 3000 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p2 | drop | 3001 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p2 | drop | 3002 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p2 | drop | 3003 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p2 | drop | 3004 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p2 | drop | 3005 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p2 | drop | 3006 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p2 | drop | 3007 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p2 | drop | 3008 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p2 | drop | 3009 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p3 | drop | 3000 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p3 | drop | 3001 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p3 | drop | 3002 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p3 | drop | 3003 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p3 | drop | 3004 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p3 | drop | 3005 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p3 | drop | 3006 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p3 | drop | 3007 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p3 | drop | 3008 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| taxi | p3 | drop | 3009 | 6/9 = 0.667 | 11 | 6/7 = 0.857 | 6 | at(taxi,L1) -> delivered(P); delivered(P) -> R; delivered(P) -> beta |
| office | - | pickup | 3000 | 6/8 = 0.750 | 6 | 5/6 = 0.833 | 3 | with(X) -> beta; with(X) -> with(X) |
| office | - | pickup | 3001 | 7/8 = 0.875 | 3 | 5/6 = 0.833 | 0 | with(X) -> with(X) |
| office | - | pickup | 3002 | 6/8 = 0.750 | 6 | 5/6 = 0.833 | 2 | with(X) -> beta; with(X) -> with(X) |
| office | - | pickup | 3003 | 6/8 = 0.750 | 6 | 5/6 = 0.833 | 3 | with(X) -> beta; with(X) -> with(X) |
| office | - | pickup | 3004 | 7/8 = 0.875 | 3 | 5/6 = 0.833 | 0 | with(X) -> with(X) |
| office | - | pickup | 3005 | 6/8 = 0.750 | 6 | 5/6 = 0.833 | 2 | with(X) -> beta; with(X) -> with(X) |
| office | - | pickup | 3006 | 6/8 = 0.750 | 6 | 5/6 = 0.833 | 3 | with(X) -> beta; with(X) -> with(X) |
| office | - | pickup | 3007 | 7/8 = 0.875 | 3 | 5/6 = 0.833 | 0 | with(X) -> with(X) |
| office | - | pickup | 3008 | 6/8 = 0.750 | 6 | 5/6 = 0.833 | 2 | with(X) -> beta; with(X) -> with(X) |
| office | - | pickup | 3009 | 6/8 = 0.750 | 6 | 5/6 = 0.833 | 3 | with(X) -> beta; with(X) -> with(X) |
| office | - | deliver | 3000 | 6/9 = 0.667 | 6 | 6/7 = 0.857 | 3 | delivered(X) -> R; delivered(X) -> beta; office(L) -> delivered(X) |
| office | - | deliver | 3001 | 7/9 = 0.778 | 7 | 7/7 = 1.000 | 5 | delivered(X) -> R; delivered(X) -> beta |
| office | - | deliver | 3002 | 6/9 = 0.667 | 7 | 6/7 = 0.857 | 5 | delivered(X) -> R; delivered(X) -> beta; office(L) -> delivered(X) |
| office | - | deliver | 3003 | 6/9 = 0.667 | 6 | 6/7 = 0.857 | 3 | delivered(X) -> R; delivered(X) -> beta; office(L) -> delivered(X) |
| office | - | deliver | 3004 | 7/9 = 0.778 | 7 | 7/7 = 1.000 | 5 | delivered(X) -> R; delivered(X) -> beta |
| office | - | deliver | 3005 | 6/9 = 0.667 | 7 | 6/7 = 0.857 | 5 | delivered(X) -> R; delivered(X) -> beta; office(L) -> delivered(X) |
| office | - | deliver | 3006 | 6/9 = 0.667 | 6 | 6/7 = 0.857 | 3 | delivered(X) -> R; delivered(X) -> beta; office(L) -> delivered(X) |
| office | - | deliver | 3007 | 7/9 = 0.778 | 7 | 7/7 = 1.000 | 5 | delivered(X) -> R; delivered(X) -> beta |
| office | - | deliver | 3008 | 6/9 = 0.667 | 7 | 6/7 = 0.857 | 5 | delivered(X) -> R; delivered(X) -> beta; office(L) -> delivered(X) |
| office | - | deliver | 3009 | 6/9 = 0.667 | 6 | 6/7 = 0.857 | 3 | delivered(X) -> R; delivered(X) -> beta; office(L) -> delivered(X) |
| boxworld | - | pick_key | 3000 | 3/9 = 0.333 | 24 | 3/7 = 0.429 | 21 | a -> agent-at(L1); agent-at(L1) -> own(K); direction(K,Dir2) -> own(K); neighbor(Dir,C) -> agent-at(L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3001 | 3/9 = 0.333 | 23 | 3/7 = 0.429 | 18 | a -> agent-at(L1); agent-at(L1) -> own(K); agent-at(L2) -> agent-at(L1); neighbor(Dir,C) -> agent-at(L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3002 | 2/9 = 0.222 | 23 | 2/7 = 0.286 | 20 | a -> agent-at(L1); agent-at(L1) -> own(K); agent-at(L2) -> agent-at(L1); direction(K,Dir2) -> own(K); neighbor(Dir,C) -> agent-at(L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3003 | 4/9 = 0.444 | 29 | 4/7 = 0.571 | 24 | a -> agent-at(L1); agent-at(L1) -> own(K); neighbor(Dir,C) -> agent-at(L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3004 | 2/9 = 0.222 | 19 | 2/7 = 0.286 | 16 | a -> agent-at(L1); agent-at(L1) -> own(K); agent-at(L2) -> agent-at(L1); direction(K,Dir2) -> own(K); neighbor(Dir,C) -> agent-at(L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3005 | 2/9 = 0.222 | 23 | 2/7 = 0.286 | 20 | a -> agent-at(L1); agent-at(L1) -> own(K); agent-at(L2) -> agent-at(L1); direction(K,Dir2) -> own(K); neighbor(Dir,C) -> agent-at(L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3006 | 3/9 = 0.333 | 24 | 3/7 = 0.429 | 21 | a -> agent-at(L1); agent-at(L1) -> own(K); direction(K,Dir2) -> own(K); neighbor(Dir,C) -> agent-at(L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3007 | 2/9 = 0.222 | 19 | 2/7 = 0.286 | 16 | a -> agent-at(L1); agent-at(L1) -> own(K); agent-at(L2) -> agent-at(L1); direction(K,Dir2) -> own(K); neighbor(Dir,C) -> agent-at(L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3008 | 2/9 = 0.222 | 23 | 2/7 = 0.286 | 20 | a -> agent-at(L1); agent-at(L1) -> own(K); agent-at(L2) -> agent-at(L1); direction(K,Dir2) -> own(K); neighbor(Dir,C) -> agent-at(L1); own(K) -> R; own(K) -> beta |
| boxworld | - | pick_key | 3009 | 3/9 = 0.333 | 24 | 3/7 = 0.429 | 21 | a -> agent-at(L1); agent-at(L1) -> own(K); direction(K,Dir2) -> own(K); neighbor(Dir,C) -> agent-at(L1); own(K) -> R; own(K) -> beta |
| boxworld | - | unlock | 3000 | 4/9 = 0.444 | 35 | 4/7 = 0.571 | 29 | a -> agent-at(L1); agent-at(L1) -> open(L); neighbor(Dir,C) -> agent-at(L1); open(L) -> R; open(L) -> beta |
| boxworld | - | unlock | 3001 | 3/9 = 0.333 | 27 | 3/7 = 0.429 | 23 | a -> agent-at(L1); agent-at(L1) -> open(L); direction(L,Dir2) -> open(L); neighbor(Dir,C) -> agent-at(L1); open(L) -> R; open(L) -> beta |
| boxworld | - | unlock | 3002 | 3/9 = 0.333 | 27 | 3/7 = 0.429 | 23 | a -> agent-at(L1); agent-at(L1) -> open(L); direction(L,Dir2) -> open(L); neighbor(Dir,C) -> agent-at(L1); open(L) -> R; open(L) -> beta |
| boxworld | - | unlock | 3003 | 3/9 = 0.333 | 29 | 3/7 = 0.429 | 25 | a -> agent-at(L1); agent-at(L1) -> open(L); direction(L,Dir2) -> open(L); neighbor(Dir,C) -> agent-at(L1); open(L) -> R; open(L) -> beta |
| boxworld | - | unlock | 3004 | 3/9 = 0.333 | 29 | 3/7 = 0.429 | 24 | a -> agent-at(L1); agent-at(L1) -> open(L); agent-at(L2) -> agent-at(L1); neighbor(Dir,C) -> agent-at(L1); open(L) -> R; open(L) -> beta |
| boxworld | - | unlock | 3005 | 3/9 = 0.333 | 27 | 3/7 = 0.429 | 23 | a -> agent-at(L1); agent-at(L1) -> open(L); direction(L,Dir2) -> open(L); neighbor(Dir,C) -> agent-at(L1); open(L) -> R; open(L) -> beta |
| boxworld | - | unlock | 3006 | 3/9 = 0.333 | 29 | 3/7 = 0.429 | 25 | a -> agent-at(L1); agent-at(L1) -> open(L); direction(L,Dir2) -> open(L); neighbor(Dir,C) -> agent-at(L1); open(L) -> R; open(L) -> beta |
| boxworld | - | unlock | 3007 | 2/9 = 0.222 | 24 | 2/7 = 0.286 | 21 | a -> agent-at(L1); agent-at(L1) -> open(L); agent-at(L2) -> agent-at(L1); direction(L,Dir2) -> open(L); neighbor(Dir,C) -> agent-at(L1); open(L) -> R; open(L) -> beta |
| boxworld | - | unlock | 3008 | 3/9 = 0.333 | 25 | 3/7 = 0.429 | 21 | a -> agent-at(L1); agent-at(L1) -> open(L); direction(L,Dir2) -> open(L); neighbor(Dir,C) -> agent-at(L1); open(L) -> R; open(L) -> beta |
| boxworld | - | unlock | 3009 | 4/9 = 0.444 | 35 | 4/7 = 0.571 | 29 | a -> agent-at(L1); agent-at(L1) -> open(L); neighbor(Dir,C) -> agent-at(L1); open(L) -> R; open(L) -> beta |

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
| taxi | p1 | pickup | `in(P,taxi) -> in(P,taxi)` | operator statement | 0/10 |
| taxi | p2 | pickup | `a -> at(P,L)` | added: at(P,L)' dynamics | 10/10 |
| taxi | p2 | pickup | `a -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p2 | pickup | `a -> in(P,taxi)` | added: action -> target | 10/10 |
| taxi | p2 | pickup | `at(P,L) -> at(P,L)` | added: at(P,L)' dynamics | 10/10 |
| taxi | p2 | pickup | `at(P,L) -> in(P,taxi)` | operator statement | 10/10 |
| taxi | p2 | pickup | `at(taxi,L1) -> at(P,L)` | added: at(P,L)' dynamics | 10/10 |
| taxi | p2 | pickup | `at(taxi,L1) -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p2 | pickup | `at(taxi,L1) -> in(P,taxi)` | operator statement | 10/10 |
| taxi | p2 | pickup | `in(P,taxi) -> R` | operator reward R_o | 0/10 |
| taxi | p2 | pickup | `in(P,taxi) -> beta` | operator termination | 0/10 |
| taxi | p2 | pickup | `in(P,taxi) -> in(P,taxi)` | operator statement | 0/10 |
| taxi | p3 | pickup | `a -> at(P,L)` | added: at(P,L)' dynamics | 10/10 |
| taxi | p3 | pickup | `a -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p3 | pickup | `a -> in(P,taxi)` | added: action -> target | 10/10 |
| taxi | p3 | pickup | `at(P,L) -> at(P,L)` | added: at(P,L)' dynamics | 10/10 |
| taxi | p3 | pickup | `at(P,L) -> in(P,taxi)` | operator statement | 10/10 |
| taxi | p3 | pickup | `at(taxi,L1) -> at(P,L)` | added: at(P,L)' dynamics | 10/10 |
| taxi | p3 | pickup | `at(taxi,L1) -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p3 | pickup | `at(taxi,L1) -> in(P,taxi)` | operator statement | 10/10 |
| taxi | p3 | pickup | `in(P,taxi) -> R` | operator reward R_o | 0/10 |
| taxi | p3 | pickup | `in(P,taxi) -> beta` | operator termination | 0/10 |
| taxi | p3 | pickup | `in(P,taxi) -> in(P,taxi)` | operator statement | 0/10 |
| taxi | p1 | drop | `a -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p1 | drop | `a -> delivered(P)` | added: action -> target | 10/10 |
| taxi | p1 | drop | `at(taxi,L1) -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p1 | drop | `at(taxi,L1) -> delivered(P)` | operator statement | 0/10 |
| taxi | p1 | drop | `delivered(P) -> R` | operator reward R_o | 0/10 |
| taxi | p1 | drop | `delivered(P) -> beta` | operator termination | 0/10 |
| taxi | p1 | drop | `delivered(P) -> delivered(P)` | operator statement | 10/10 |
| taxi | p1 | drop | `dest(P,L) -> delivered(P)` | operator statement | 10/10 |
| taxi | p1 | drop | `in(P,taxi) -> delivered(P)` | operator statement | 10/10 |
| taxi | p2 | drop | `a -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p2 | drop | `a -> delivered(P)` | added: action -> target | 10/10 |
| taxi | p2 | drop | `at(taxi,L1) -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p2 | drop | `at(taxi,L1) -> delivered(P)` | operator statement | 0/10 |
| taxi | p2 | drop | `delivered(P) -> R` | operator reward R_o | 0/10 |
| taxi | p2 | drop | `delivered(P) -> beta` | operator termination | 0/10 |
| taxi | p2 | drop | `delivered(P) -> delivered(P)` | operator statement | 10/10 |
| taxi | p2 | drop | `dest(P,L) -> delivered(P)` | operator statement | 10/10 |
| taxi | p2 | drop | `in(P,taxi) -> delivered(P)` | operator statement | 10/10 |
| taxi | p3 | drop | `a -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p3 | drop | `a -> delivered(P)` | added: action -> target | 10/10 |
| taxi | p3 | drop | `at(taxi,L1) -> at(taxi,L2)` | movement statement | 10/10 |
| taxi | p3 | drop | `at(taxi,L1) -> delivered(P)` | operator statement | 0/10 |
| taxi | p3 | drop | `delivered(P) -> R` | operator reward R_o | 0/10 |
| taxi | p3 | drop | `delivered(P) -> beta` | operator termination | 0/10 |
| taxi | p3 | drop | `delivered(P) -> delivered(P)` | operator statement | 10/10 |
| taxi | p3 | drop | `dest(P,L) -> delivered(P)` | operator statement | 10/10 |
| taxi | p3 | drop | `in(P,taxi) -> delivered(P)` | operator statement | 10/10 |
| office | - | pickup | `a -> at(agent,L2)` | movement statement | 10/10 |
| office | - | pickup | `a -> with(X)` | added: action -> target | 10/10 |
| office | - | pickup | `at(X,L) -> with(X)` | operator statement | 10/10 |
| office | - | pickup | `at(agent,L1) -> at(agent,L2)` | movement statement | 10/10 |
| office | - | pickup | `at(agent,L1) -> with(X)` | operator statement | 10/10 |
| office | - | pickup | `with(X) -> R` | operator reward R_o | 10/10 |
| office | - | pickup | `with(X) -> beta` | operator termination | 3/10 |
| office | - | pickup | `with(X) -> with(X)` | operator statement | 0/10 |
| office | - | deliver | `a -> at(agent,L2)` | movement statement | 10/10 |
| office | - | deliver | `a -> delivered(X)` | added: action -> target | 10/10 |
| office | - | deliver | `at(agent,L1) -> at(agent,L2)` | movement statement | 10/10 |
| office | - | deliver | `at(agent,L1) -> delivered(X)` | operator statement | 10/10 |
| office | - | deliver | `delivered(X) -> R` | operator reward R_o | 0/10 |
| office | - | deliver | `delivered(X) -> beta` | operator termination | 0/10 |
| office | - | deliver | `delivered(X) -> delivered(X)` | operator statement | 10/10 |
| office | - | deliver | `office(L) -> delivered(X)` | operator statement | 3/10 |
| office | - | deliver | `with(X) -> delivered(X)` | operator statement | 10/10 |
| boxworld | - | pick_key | `a -> agent-at(L1)` | movement statement | 0/10 |
| boxworld | - | pick_key | `a -> own(K)` | added: action -> target | 10/10 |
| boxworld | - | pick_key | `agent-at(L1) -> own(K)` | operator statement | 0/10 |
| boxworld | - | pick_key | `agent-at(L2) -> agent-at(L1)` | movement statement | 4/10 |
| boxworld | - | pick_key | `direction(K,Dir2) -> own(K)` | operator statement | 2/10 |
| boxworld | - | pick_key | `neighbor(Dir,C) -> agent-at(L1)` | movement statement | 0/10 |
| boxworld | - | pick_key | `own(K) -> R` | operator reward R_o | 0/10 |
| boxworld | - | pick_key | `own(K) -> beta` | operator termination | 0/10 |
| boxworld | - | pick_key | `own(K) -> own(K)` | operator statement | 10/10 |
| boxworld | - | unlock | `a -> agent-at(L1)` | movement statement | 0/10 |
| boxworld | - | unlock | `a -> open(L)` | added: action -> target | 10/10 |
| boxworld | - | unlock | `agent-at(L1) -> open(L)` | operator statement | 0/10 |
| boxworld | - | unlock | `agent-at(L2) -> agent-at(L1)` | movement statement | 8/10 |
| boxworld | - | unlock | `direction(L,Dir2) -> open(L)` | operator statement | 3/10 |
| boxworld | - | unlock | `neighbor(Dir,C) -> agent-at(L1)` | movement statement | 0/10 |
| boxworld | - | unlock | `open(L) -> R` | operator reward R_o | 0/10 |
| boxworld | - | unlock | `open(L) -> beta` | operator termination | 0/10 |
| boxworld | - | unlock | `open(L) -> open(L)` | operator statement | 10/10 |

## Representative run per figure panel

Runs at the lower-median recall (with R/beta); of those, the one closest to the majority edge and kept sets (symmetric difference), then the lowest seed.

- taxi pickup (p1): seed 3001, recall 0.727 (median 0.727, lower median 0.727, runs at it [3000, 3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008, 3009]), distance to majority 0, extra 9; kept ['at(P,Location)', 'at(taxi,Location)']
  - figure draws seed 3001: at the lower median True
- office pickup (-): seed 3000, recall 0.750 (median 0.750, lower median 0.750, runs at it [3000, 3002, 3003, 3005, 3006, 3008, 3009]), distance to majority 1, extra 6; kept ['at(X,Location)', 'at(agent,Location)', 'with(X)']
  - figure draws seed 3002: at the lower median True
- boxworld pick_key (-): seed 3002, recall 0.222 (median 0.278, lower median 0.222, runs at it [3002, 3004, 3005, 3007, 3008]), distance to majority 1, extra 23; kept ['at(K,Location)', 'at(agent,Location)', 'neighbor(Dir,K)']
  - figure draws seed 3002: at the lower median True
