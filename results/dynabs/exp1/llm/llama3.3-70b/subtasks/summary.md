# Taxi per-subtask success (1b; 1g is identical)

Pooled over the runs of a setting and their evaluation episodes (each run: its final learner, recomputed, then 200 episodes at the evaluation's exploration rate 0.01). An episode succeeds when every passenger is delivered. `compounded` = (pickup x drop)^passengers, from the per-call rates.

## stored

| passengers | runs | episodes | episode success | pickup success (calls) | drop success (calls) | compounded | passengers delivered | pickup calls: wrong passenger / timeout / other | drop calls: timeout / other | failed episodes: timeout (after a wrong pickup) / other | final evaluation success (20 episodes), median |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 2000 | 0.983 | 0.983 (2000) | 0.999 (1966) | 0.983 | 0.983 | 0 / 34 / 0 | 1 / 0 | 35 (0) / 0 | 1.000 |
| 2 | 10 | 2000 | 0.910 | 0.958 (3969) | 0.996 (3805) | 0.909 | 0.947 | 4 / 164 / 0 | 16 / 0 | 180 (0) / 0 | 0.900 |
| 3 | 10 | 2000 | 0.793 | 0.912 (5735) | 0.997 (5338) | 0.752 | 0.887 | 107 / 397 / 0 | 17 / 0 | 414 (10) / 0 | 0.775 |

## fitted

| passengers | runs | episodes | episode success | pickup success (calls) | drop success (calls) | compounded | passengers delivered | pickup calls: wrong passenger / timeout / other | drop calls: timeout / other | failed episodes: timeout (after a wrong pickup) / other | final evaluation success (20 episodes), median |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 2000 | 0.999 | 0.999 (2000) | 1.000 (1998) | 0.999 | 0.999 | 0 / 2 / 0 | 0 / 0 | 2 (0) / 0 | 1.000 |
| 2 | 10 | 2000 | 0.998 | 0.999 (3996) | 1.000 (3992) | 0.998 | 0.998 | 0 / 4 / 0 | 0 / 0 | 4 (0) / 0 | 1.000 |
| 3 | 10 | 2000 | 0.996 | 0.999 (5986) | 0.999 (5980) | 0.995 | 0.996 | 1 / 6 / 0 | 3 / 0 | 9 (0) / 0 | 1.000 |
