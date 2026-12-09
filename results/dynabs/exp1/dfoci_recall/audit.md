# D-FOCI as stored: statements, implied edges, action edges

Script `scripts/dynabs_dfoci_audit.py`. Files: `reprel/dfoci/{taxi,office_table1,boxworld_table1}.yaml` (the ones the reference runs load; `office.yaml` and `boxworld.yaml` are older copies, checked in `abstraction_check.md`).

## taxi (`taxi.yaml`)

Statements exactly as stored:

```yaml
reward_parents:
- at(taxi,L1)
- move(Dir)
- wall(L1,Dir)
statements:
- influences:
  - at(taxi,L1)
  - move(Dir)
  - wall(L1,Dir)
  target: at(taxi,L2)
- operator: pickup(P)
  influences:
  - at(taxi,L1)
  - at(P,L)
  - in(P,taxi)
  target: in(P,taxi)
- operator: drop(P)
  influences:
  - at(taxi,L1)
  - in(P,taxi)
  - dest(P,L)
  - delivered(P)
  target: delivered(P)
operators:
  pickup(P):
    reward_parents:
    - in(P,taxi)
    termination_parents:
    - in(P,taxi)
  drop(P):
    reward_parents:
    - delivered(P)
    termination_parents:
    - delivered(P)
```

### pickup: edges implied by the stored statements (11)

| edge | from |
|---|---|
| `a -> R` | step reward |
| `a -> at(taxi,L2)` | movement statement |
| `at(P,L) -> in(P,taxi)` | operator statement |
| `at(taxi,L1) -> R` | step reward |
| `at(taxi,L1) -> at(taxi,L2)` | movement statement |
| `at(taxi,L1) -> in(P,taxi)` | operator statement |
| `in(P,taxi) -> R` | operator reward |
| `in(P,taxi) -> beta` | operator termination |
| `in(P,taxi) -> in(P,taxi)` | operator statement |
| `wall(L1,Dir) -> R` | step reward |
| `wall(L1,Dir) -> at(taxi,L2)` | movement statement |

Action edges: `a -> in(P,taxi)'` (operator target) **missing**; action edges present: `a -> R`, `a -> at(taxi,L2)`.

Predicates that change on the stored rows of this operator (1d, final rows of all runs, in scope) and their D-FOCI dynamics:

| predicate (DBN column) | rows where it changes | D-FOCI statement for it | a among its parents |
|---|---|---|---|
| `at(P,Location)` | 18210/1331766 | **none** | **no** |
| `at(taxi,Location)` | 743241/1331766 | `at(taxi,L2)'` | yes |
| `in(P,taxi)` | 18210/1331766 | `in(P,taxi)'` | **no** |

### drop: edges implied by the stored statements (12)

| edge | from |
|---|---|
| `a -> R` | step reward |
| `a -> at(taxi,L2)` | movement statement |
| `at(taxi,L1) -> R` | step reward |
| `at(taxi,L1) -> at(taxi,L2)` | movement statement |
| `at(taxi,L1) -> delivered(P)` | operator statement |
| `delivered(P) -> R` | operator reward |
| `delivered(P) -> beta` | operator termination |
| `delivered(P) -> delivered(P)` | operator statement |
| `dest(P,L) -> delivered(P)` | operator statement |
| `in(P,taxi) -> delivered(P)` | operator statement |
| `wall(L1,Dir) -> R` | step reward |
| `wall(L1,Dir) -> at(taxi,L2)` | movement statement |

Action edges: `a -> delivered(P)'` (operator target) **missing**; action edges present: `a -> R`, `a -> at(taxi,L2)`.

Predicates that change on the stored rows of this operator (1d, final rows of all runs, in scope) and their D-FOCI dynamics:

| predicate (DBN column) | rows where it changes | D-FOCI statement for it | a among its parents |
|---|---|---|---|
| `at(P,Location)` | 18623/1670214 | **none** | **no** |
| `at(taxi,Location)` | 946871/1670214 | `at(taxi,L2)'` | yes |
| `delivered(P)` | 18623/1670214 | `delivered(P)'` | **no** |
| `in(P,taxi)` | 18623/1670214 | **none** | **no** |

## office (`office_table1.yaml`)

Statements exactly as stored:

```yaml
reward_parents:
- at(agent,L1)
- move(Dir)
statements:
- influences:
  - at(agent,L1)
  - move(Dir)
  target: at(agent,L2)
- operator: pickup(X)
  influences:
  - at(agent,L1)
  - at(X,L)
  - with(X)
  target: with(X)
- operator: deliver(X)
  influences:
  - at(agent,L1)
  - with(X)
  - office(L)
  - delivered(X)
  target: delivered(X)
operators:
  pickup(X):
    reward_parents:
    - with(X)
    termination_parents:
    - with(X)
  deliver(X):
    reward_parents:
    - delivered(X)
    termination_parents:
    - delivered(X)
```

### pickup: edges implied by the stored statements (9)

| edge | from |
|---|---|
| `a -> R` | step reward |
| `a -> at(agent,L2)` | movement statement |
| `at(X,L) -> with(X)` | operator statement |
| `at(agent,L1) -> R` | step reward |
| `at(agent,L1) -> at(agent,L2)` | movement statement |
| `at(agent,L1) -> with(X)` | operator statement |
| `with(X) -> R` | operator reward |
| `with(X) -> beta` | operator termination |
| `with(X) -> with(X)` | operator statement |

Action edges: `a -> with(X)'` (operator target) **missing**; action edges present: `a -> R`, `a -> at(agent,L2)`.

Predicates that change on the stored rows of this operator (1d, final rows of all runs, in scope) and their D-FOCI dynamics:

| predicate (DBN column) | rows where it changes | D-FOCI statement for it | a among its parents |
|---|---|---|---|
| `at(agent,Location)` | 378948/443260 | `at(agent,L2)'` | yes |
| `with(X)` | 14161/443260 | `with(X)'` | **no** |

### deliver: edges implied by the stored statements (10)

| edge | from |
|---|---|
| `a -> R` | step reward |
| `a -> at(agent,L2)` | movement statement |
| `at(agent,L1) -> R` | step reward |
| `at(agent,L1) -> at(agent,L2)` | movement statement |
| `at(agent,L1) -> delivered(X)` | operator statement |
| `delivered(X) -> R` | operator reward |
| `delivered(X) -> beta` | operator termination |
| `delivered(X) -> delivered(X)` | operator statement |
| `office(L) -> delivered(X)` | operator statement |
| `with(X) -> delivered(X)` | operator statement |

Action edges: `a -> delivered(X)'` (operator target) **missing**; action edges present: `a -> R`, `a -> at(agent,L2)`.

Predicates that change on the stored rows of this operator (1d, final rows of all runs, in scope) and their D-FOCI dynamics:

| predicate (DBN column) | rows where it changes | D-FOCI statement for it | a among its parents |
|---|---|---|---|
| `at(agent,Location)` | 473279/556987 | `at(agent,L2)'` | yes |
| `delivered(X)` | 13693/556987 | `delivered(X)'` | **no** |
| `with(X)` | 13693/556987 | **none** | **no** |

## boxworld (`boxworld_table1.yaml`)

Statements exactly as stored:

```yaml
reward_parents:
- neighbor(Dir,C)
- agent-at(L1)
- move(D)
statements:
- influences:
  - neighbor(Dir,C)
  - agent-at(L2)
  - move(D)
  target: agent-at(L1)
- operator: pick_key(K)
  influences:
  - agent-at(L1)
  - direction(K,Dir2)
  - own(K)
  target: own(K)
- operator: unlock(L)
  influences:
  - agent-at(L1)
  - direction(L,Dir2)
  - open(L)
  target: open(L)
operators:
  pick_key(K):
    reward_parents:
    - own(K)
    termination_parents:
    - own(K)
  unlock(L):
    reward_parents:
    - open(L)
    termination_parents:
    - open(L)
```

### pick_key: edges implied by the stored statements (11)

| edge | from |
|---|---|
| `a -> R` | step reward |
| `a -> agent-at(L1)` | movement statement |
| `agent-at(L1) -> R` | step reward |
| `agent-at(L1) -> own(K)` | operator statement |
| `agent-at(L2) -> agent-at(L1)` | movement statement |
| `direction(K,Dir2) -> own(K)` | operator statement |
| `neighbor(Dir,C) -> R` | step reward |
| `neighbor(Dir,C) -> agent-at(L1)` | movement statement |
| `own(K) -> R` | operator reward |
| `own(K) -> beta` | operator termination |
| `own(K) -> own(K)` | operator statement |

Action edges: `a -> own(K)'` (operator target) **missing**; action edges present: `a -> R`, `a -> agent-at(L1)`.

Predicates that change on the stored rows of this operator (1d, final rows of all runs, in scope) and their D-FOCI dynamics:

| predicate (DBN column) | rows where it changes | D-FOCI statement for it | a among its parents |
|---|---|---|---|
| `at(K,Location)` | 47323/465180 | **none** | **no** |
| `at(agent,Location)` | 363385/465180 | **none** | **no** |
| `direction(K,Dir)` | 136468/465180 | **none** | **no** |
| `direction(Lock,Dir)` | 160722/465180 | **none** | **no** |
| `neighbor(Dir,K)` | 131392/465180 | **none** | **no** |
| `neighbor(Dir,Lock)` | 106807/465180 | **none** | **no** |
| `neighbor(Dir,Sensed)` | 305739/465180 | **none** | **no** |
| `own(K)` | 47323/465180 | `own(K)'` | **no** |

### unlock: edges implied by the stored statements (11)

| edge | from |
|---|---|
| `a -> R` | step reward |
| `a -> agent-at(L1)` | movement statement |
| `agent-at(L1) -> R` | step reward |
| `agent-at(L1) -> open(L)` | operator statement |
| `agent-at(L2) -> agent-at(L1)` | movement statement |
| `direction(L,Dir2) -> open(L)` | operator statement |
| `neighbor(Dir,C) -> R` | step reward |
| `neighbor(Dir,C) -> agent-at(L1)` | movement statement |
| `open(L) -> R` | operator reward |
| `open(L) -> beta` | operator termination |
| `open(L) -> open(L)` | operator statement |

Action edges: `a -> open(L)'` (operator target) **missing**; action edges present: `a -> R`, `a -> agent-at(L1)`.

Predicates that change on the stored rows of this operator (1d, final rows of all runs, in scope) and their D-FOCI dynamics:

| predicate (DBN column) | rows where it changes | D-FOCI statement for it | a among its parents |
|---|---|---|---|
| `at(L,Location)` | 31272/535433 | **none** | **no** |
| `at(agent,Location)` | 446029/535433 | **none** | **no** |
| `direction(Key,Dir)` | 194547/535433 | **none** | **no** |
| `direction(L,Dir)` | 146598/535433 | **none** | **no** |
| `locked(Key)` | 31272/535433 | **none** | **no** |
| `neighbor(Dir,Key)` | 178305/535433 | **none** | **no** |
| `neighbor(Dir,L)` | 132402/535433 | **none** | **no** |
| `neighbor(Dir,Sensed)` | 303453/535433 | **none** | **no** |
| `open(L)` | 31272/535433 | `open(L)'` | **no** |
| `own(Key)` | 31272/535433 | **none** | **no** |

