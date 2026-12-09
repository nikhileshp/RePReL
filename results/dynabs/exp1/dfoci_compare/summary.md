# LARGO (1d) final DBNs against the D-FOCI statements

Script `scripts/dynabs_dfoci_compare.py`; per edge, the runs whose final DBN has it. Mapping of names and scope: the script's docstring.

## taxi, pickup (30 runs)

D-FOCI edges present in every run: 6 of 11; edges into D-FOCI's targets that D-FOCI lacks: 4 (4 in every run).

| kind | edge | runs with it |
|---|---|---|
| D-FOCI edge | `at(P,L) -> in(P,taxi)` | 30/30 |
| D-FOCI edge | `at(taxi,L1) -> at(taxi,L2)` | 30/30 |
| D-FOCI edge | `at(taxi,L1) -> in(P,taxi)` | 30/30 |
| D-FOCI edge | `at(taxi,L1) -> reward` | 30/30 |
| D-FOCI edge | `in(P,taxi) -> in(P,taxi)` | 0/30 |
| D-FOCI edge | `in(P,taxi) -> reward` | 0/30 |
| D-FOCI edge | `in(P,taxi) -> terminated` | 0/30 |
| D-FOCI edge | `move(Dir) -> at(taxi,L2)` | 30/30 |
| D-FOCI edge | `move(Dir) -> reward` | 30/30 |
| D-FOCI edge | `wall(L1,Dir) -> at(taxi,L2)` | 0/30 |
| D-FOCI edge | `wall(L1,Dir) -> reward` | 0/30 |
| not in D-FOCI | `action -> in(P,taxi)` | 30/30 |
| not in D-FOCI | `at(P,Location) -> reward` | 30/30 |
| not in D-FOCI | `at(P,Location) -> terminated` | 30/30 |
| not in D-FOCI | `at(taxi,Location) -> terminated` | 30/30 |

Other targets: 7 edges, `action -> at(P,Location)` 30/30, `action -> delivered(P)` 30/30, `at(P,Location) -> at(P,Location)` 30/30, `at(taxi,Location) -> at(P,Location)` 30/30, `delivered(P) -> delivered(P)` 26/30, `dest(P,Location) -> delivered(P)` 18/30, `dest(P,Location) -> dest(P,Location)` 30/30

## taxi, drop (30 runs)

D-FOCI edges present in every run: 7 of 12; edges into D-FOCI's targets that D-FOCI lacks: 4 (4 in every run).

| kind | edge | runs with it |
|---|---|---|
| D-FOCI edge | `at(taxi,L1) -> at(taxi,L2)` | 30/30 |
| D-FOCI edge | `at(taxi,L1) -> delivered(P)` | 0/30 |
| D-FOCI edge | `at(taxi,L1) -> reward` | 30/30 |
| D-FOCI edge | `delivered(P) -> delivered(P)` | 30/30 |
| D-FOCI edge | `delivered(P) -> reward` | 0/30 |
| D-FOCI edge | `delivered(P) -> terminated` | 0/30 |
| D-FOCI edge | `dest(P,L) -> delivered(P)` | 30/30 |
| D-FOCI edge | `in(P,taxi) -> delivered(P)` | 30/30 |
| D-FOCI edge | `move(Dir) -> at(taxi,L2)` | 30/30 |
| D-FOCI edge | `move(Dir) -> reward` | 30/30 |
| D-FOCI edge | `wall(L1,Dir) -> at(taxi,L2)` | 0/30 |
| D-FOCI edge | `wall(L1,Dir) -> reward` | 0/30 |
| not in D-FOCI | `action -> delivered(P)` | 30/30 |
| not in D-FOCI | `at(taxi,Location) -> terminated` | 30/30 |
| not in D-FOCI | `dest(P,Location) -> reward` | 30/30 |
| not in D-FOCI | `dest(P,Location) -> terminated` | 30/30 |

Other targets: 6 edges, `action -> at(P,Location)` 30/30, `action -> in(P,taxi)` 30/30, `at(taxi,Location) -> at(P,Location)` 30/30, `dest(P,Location) -> at(P,Location)` 30/30, `dest(P,Location) -> dest(P,Location)` 30/30, `in(P,taxi) -> in(P,taxi)` 30/30

## office, pickup (10 runs)

D-FOCI edges present in every run: 6 of 9; edges into D-FOCI's targets that D-FOCI lacks: 5 (2 in every run).

| kind | edge | runs with it |
|---|---|---|
| D-FOCI edge | `at(X,L) -> with(X)` | 10/10 |
| D-FOCI edge | `at(agent,L1) -> at(agent,L2)` | 10/10 |
| D-FOCI edge | `at(agent,L1) -> reward` | 10/10 |
| D-FOCI edge | `at(agent,L1) -> with(X)` | 10/10 |
| D-FOCI edge | `move(Dir) -> at(agent,L2)` | 10/10 |
| D-FOCI edge | `move(Dir) -> reward` | 3/10 |
| D-FOCI edge | `with(X) -> reward` | 10/10 |
| D-FOCI edge | `with(X) -> terminated` | 3/10 |
| D-FOCI edge | `with(X) -> with(X)` | 0/10 |
| not in D-FOCI | `action -> terminated` | 7/10 |
| not in D-FOCI | `action -> with(X)` | 10/10 |
| not in D-FOCI | `at(agent,Location) -> terminated` | 10/10 |
| not in D-FOCI | `delivered(X) -> terminated` | 3/10 |
| not in D-FOCI | `wall(Location,Dir) -> at(agent,Location)` | 4/10 |

Other targets: 2 edges, `at(X,Location) -> delivered(X)` 7/10, `with(X) -> delivered(X)` 7/10

## office, deliver (10 runs)

D-FOCI edges present in every run: 6 of 10; edges into D-FOCI's targets that D-FOCI lacks: 4 (2 in every run).

| kind | edge | runs with it |
|---|---|---|
| D-FOCI edge | `at(agent,L1) -> at(agent,L2)` | 10/10 |
| D-FOCI edge | `at(agent,L1) -> delivered(X)` | 10/10 |
| D-FOCI edge | `at(agent,L1) -> reward` | 10/10 |
| D-FOCI edge | `delivered(X) -> delivered(X)` | 10/10 |
| D-FOCI edge | `delivered(X) -> reward` | 0/10 |
| D-FOCI edge | `delivered(X) -> terminated` | 0/10 |
| D-FOCI edge | `move(Dir) -> at(agent,L2)` | 10/10 |
| D-FOCI edge | `move(Dir) -> reward` | 4/10 |
| D-FOCI edge | `office(L) -> delivered(X)` | 3/10 |
| D-FOCI edge | `with(X) -> delivered(X)` | 10/10 |
| not in D-FOCI | `action -> delivered(X)` | 10/10 |
| not in D-FOCI | `at(X,Location) -> delivered(X)` | 3/10 |
| not in D-FOCI | `at(agent,Location) -> terminated` | 10/10 |
| not in D-FOCI | `wall(Location,Dir) -> at(agent,Location)` | 6/10 |

Other targets: 5 edges, `action -> with(X)` 10/10, `at(X,Location) -> at(X,Location)` 9/10, `at(X,Location) -> with(X)` 1/10, `at(agent,Location) -> with(X)` 10/10, `with(X) -> with(X)` 3/10

## boxworld, pick_key (10 runs)

D-FOCI edges present in every run: 3 of 11; edges into D-FOCI's targets that D-FOCI lacks: 8 (4 in every run).

| kind | edge | runs with it |
|---|---|---|
| D-FOCI edge | `agent-at(L1) -> own(K)` | 0/10 |
| D-FOCI edge | `agent-at(L1) -> reward` | 0/10 |
| D-FOCI edge | `agent-at(L2) -> agent-at(L1)` | 4/10 |
| D-FOCI edge | `direction(K,Dir2) -> own(K)` | 2/10 |
| D-FOCI edge | `move(D) -> agent-at(L1)` | 0/10 |
| D-FOCI edge | `move(D) -> reward` | 10/10 |
| D-FOCI edge | `neighbor(Dir,C) -> agent-at(L1)` | 0/10 |
| D-FOCI edge | `neighbor(Dir,C) -> reward` | 10/10 |
| D-FOCI edge | `own(K) -> own(K)` | 10/10 |
| D-FOCI edge | `own(K) -> reward` | 0/10 |
| D-FOCI edge | `own(K) -> terminated` | 0/10 |
| not in D-FOCI | `action -> own(K)` | 10/10 |
| not in D-FOCI | `at(K,Location) -> agent-at(Sensed)` | 3/10 |
| not in D-FOCI | `at(K,Location) -> own(K)` | 10/10 |
| not in D-FOCI | `at(agent,Location) -> agent-at(Sensed)` | 3/10 |
| not in D-FOCI | `direction(K,Dir) -> reward` | 2/10 |
| not in D-FOCI | `direction(K,Dir) -> terminated` | 2/10 |
| not in D-FOCI | `neighbor(Dir,K) -> own(K)` | 10/10 |
| not in D-FOCI | `neighbor(Dir,K) -> terminated` | 10/10 |

Other targets: 25 edges, `action -> at(K,Location)` 10/10, `action -> at(agent,Location)` 10/10, `action -> neighbor(Dir,K)` 4/10, `action -> open(Lock)` 4/10, `at(K,Location) -> at(K,Location)` 10/10, `at(K,Location) -> direction(K,Dir)` 2/10, `at(K,Location) -> neighbor(Dir,K)` 10/10, `at(Lock,Location) -> at(Lock,Location)` 10/10, `at(Lock,Location) -> neighbor(Dir,Lock)` 6/10, `at(agent,Location) -> at(agent,Location)` 10/10, `at(agent,Location) -> direction(K,Dir)` 7/10, `at(agent,Location) -> direction(Lock,Dir)` 6/10, `at(agent,Location) -> neighbor(Dir,K)` 10/10, `at(agent,Location) -> neighbor(Dir,Lock)` 6/10, `color(K,Sensed) -> color(K,Sensed)` 7/10, `color(Lock,Sensed) -> color(Lock,Sensed)` 7/10, `direction(K,Dir) -> at(K,Location)` 2/10, `direction(K,Dir) -> direction(K,Dir)` 4/10, `direction(Lock,Dir) -> direction(Lock,Dir)` 4/10, `inside(Lock,K) -> inside(Lock,K)` 7/10, `locked(K) -> locked(K)` 10/10, `neighbor(Dir,K) -> at(K,Location)` 10/10, `neighbor(Dir,Lock) -> neighbor(Dir,Lock)` 4/10, `neighbor(Dir,Sensed) -> neighbor(Dir,Sensed)` 4/10, `open(Lock) -> open(Lock)` 7/10

## boxworld, unlock (10 runs)

D-FOCI edges present in every run: 3 of 11; edges into D-FOCI's targets that D-FOCI lacks: 11 (3 in every run).

| kind | edge | runs with it |
|---|---|---|
| D-FOCI edge | `agent-at(L1) -> open(L)` | 0/10 |
| D-FOCI edge | `agent-at(L1) -> reward` | 0/10 |
| D-FOCI edge | `agent-at(L2) -> agent-at(L1)` | 8/10 |
| D-FOCI edge | `direction(L,Dir2) -> open(L)` | 3/10 |
| D-FOCI edge | `move(D) -> agent-at(L1)` | 0/10 |
| D-FOCI edge | `move(D) -> reward` | 10/10 |
| D-FOCI edge | `neighbor(Dir,C) -> agent-at(L1)` | 0/10 |
| D-FOCI edge | `neighbor(Dir,C) -> reward` | 10/10 |
| D-FOCI edge | `open(L) -> open(L)` | 10/10 |
| D-FOCI edge | `open(L) -> reward` | 0/10 |
| D-FOCI edge | `open(L) -> terminated` | 0/10 |
| not in D-FOCI | `action -> open(L)` | 10/10 |
| not in D-FOCI | `action -> terminated` | 8/10 |
| not in D-FOCI | `at(L,Location) -> open(L)` | 6/10 |
| not in D-FOCI | `at(agent,Location) -> agent-at(Sensed)` | 2/10 |
| not in D-FOCI | `color(Key,Sensed) -> open(L)` | 2/10 |
| not in D-FOCI | `color(L,Sensed) -> open(L)` | 2/10 |
| not in D-FOCI | `direction(L,Dir) -> reward` | 3/10 |
| not in D-FOCI | `direction(L,Dir) -> terminated` | 3/10 |
| not in D-FOCI | `neighbor(Dir,L) -> open(L)` | 10/10 |
| not in D-FOCI | `neighbor(Dir,L) -> terminated` | 10/10 |
| not in D-FOCI | `own(Key) -> open(L)` | 6/10 |

Other targets: 29 edges, `action -> at(Key,Location)` 8/10, `action -> at(agent,Location)` 10/10, `action -> own(Key)` 10/10, `at(Key,Location) -> at(Key,Location)` 10/10, `at(L,Location) -> at(L,Location)` 10/10, `at(L,Location) -> at(agent,Location)` 10/10, `at(L,Location) -> direction(L,Dir)` 3/10, `at(L,Location) -> neighbor(Dir,L)` 10/10, `at(agent,Location) -> at(agent,Location)` 10/10, `at(agent,Location) -> direction(Key,Dir)` 2/10, `at(agent,Location) -> direction(L,Dir)` 7/10, `at(agent,Location) -> neighbor(Dir,Key)` 2/10, `at(agent,Location) -> neighbor(Dir,L)` 10/10, `color(Key,Sensed) -> color(Key,Sensed)` 8/10, `color(L,Sensed) -> color(L,Sensed)` 8/10, `direction(Key,Dir) -> direction(Key,Dir)` 8/10, `direction(L,Dir) -> at(L,Location)` 3/10, `direction(L,Dir) -> at(agent,Location)` 3/10, `direction(L,Dir) -> direction(L,Dir)` 8/10, `direction(L,Dir) -> own(Key)` 3/10, `inside(L,Key) -> inside(L,Key)` 8/10, `locked(Key) -> locked(Key)` 10/10, `neighbor(Dir,Key) -> neighbor(Dir,Key)` 8/10, `neighbor(Dir,L) -> at(L,Location)` 6/10, `neighbor(Dir,L) -> neighbor(Dir,L)` 8/10, `neighbor(Dir,L) -> own(Key)` 10/10, `neighbor(Dir,Sensed) -> neighbor(Dir,Sensed)` 8/10, `open(L) -> locked(Key)` 4/10, `own(Key) -> own(Key)` 10/10

