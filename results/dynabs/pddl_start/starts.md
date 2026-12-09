# PDDL-start DBNs (condition 1p), printed before any run

Source: the planner's operator definitions (`reprel/domains/*_planning.py`); builder `reprel/dynabs/pddl_start.py`. R_o and beta_o depend on the effect atoms at t+1; the DBNs here have current-step parents only, so they are given the effect atoms' parents. Office: the default layout (fixed items). Box World: the default variant (fixed6).

### taxi `pickup`

Precondition atoms (parents):

- `at(taxi,L0)` -> `at(taxi,Location)`
- `at(P,L)` -> `at(P,Location)`
- `not in(Q,taxi)` -> `in(P,taxi)`
- `not delivered(P)` -> `delivered(P)`

Effect atoms (targets at t+1; + add, - delete):

- `+in(P,taxi)` -> `in(P,taxi)`
- `+at(taxi,L)` -> `at(taxi,Location)`
- `-at(P,L)` -> `at(P,Location)`
- `-at(taxi,L0)` -> `at(taxi,Location)`

DBN (target <- parents; every other target has no parents):

- `at(P,Location)'` <- `action`, `at(P,Location)`, `at(taxi,Location)`, `delivered(P)`, `in(P,taxi)`
- `at(taxi,Location)'` <- `action`, `at(P,Location)`, `at(taxi,Location)`, `delivered(P)`, `in(P,taxi)`
- `in(P,taxi)'` <- `action`, `at(P,Location)`, `at(taxi,Location)`, `delivered(P)`, `in(P,taxi)`
- R_o <- `action`, `at(P,Location)`, `at(taxi,Location)`, `delivered(P)`, `in(P,taxi)`
- beta_o <- `action`, `at(P,Location)`, `at(taxi,Location)`, `delivered(P)`, `in(P,taxi)`

Kept (unrolled from R_o, beta_o): `at(P,Location)`, `at(taxi,Location)`, `delivered(P)`, `in(P,taxi)`

### taxi `drop`

Precondition atoms (parents):

- `at(taxi,L0)` -> `at(taxi,Location)`
- `in(P,taxi)` -> `in(P,taxi)`
- `dest(P,L)` -> `dest(P,Location)`

Effect atoms (targets at t+1; + add, - delete):

- `+delivered(P)` -> `delivered(P)`
- `+at(P,L)` -> `at(P,Location)`
- `+at(taxi,L)` -> `at(taxi,Location)`
- `-in(P,taxi)` -> `in(P,taxi)`
- `-at(taxi,L0)` -> `at(taxi,Location)`

DBN (target <- parents; every other target has no parents):

- `at(P,Location)'` <- `action`, `at(taxi,Location)`, `dest(P,Location)`, `in(P,taxi)`
- `at(taxi,Location)'` <- `action`, `at(taxi,Location)`, `dest(P,Location)`, `in(P,taxi)`
- `delivered(P)'` <- `action`, `at(taxi,Location)`, `dest(P,Location)`, `in(P,taxi)`
- `in(P,taxi)'` <- `action`, `at(taxi,Location)`, `dest(P,Location)`, `in(P,taxi)`
- R_o <- `action`, `at(taxi,Location)`, `dest(P,Location)`, `in(P,taxi)`
- beta_o <- `action`, `at(taxi,Location)`, `dest(P,Location)`, `in(P,taxi)`

Kept (unrolled from R_o, beta_o): `at(taxi,Location)`, `dest(P,Location)`, `in(P,taxi)`

### office `pickup`

Precondition atoms (parents):

- `at(agent,L0)` -> `at(agent,Location)`
- `at(X,L)` -> `at(X,Location)`
- `not with(X)` -> `with(X)`

Effect atoms (targets at t+1; + add, - delete):

- `+with(X)` -> `with(X)`
- `+at(agent,L)` -> `at(agent,Location)`
- `-at(agent,L0)` -> `at(agent,Location)`

DBN (target <- parents; every other target has no parents):

- `at(agent,Location)'` <- `action`, `at(X,Location)`, `at(agent,Location)`, `with(X)`
- `with(X)'` <- `action`, `at(X,Location)`, `at(agent,Location)`, `with(X)`
- R_o <- `action`, `at(X,Location)`, `at(agent,Location)`, `with(X)`
- beta_o <- `action`, `at(X,Location)`, `at(agent,Location)`, `with(X)`

Kept (unrolled from R_o, beta_o): `at(X,Location)`, `at(agent,Location)`, `with(X)`

### office `deliver`

Precondition atoms (parents):

- `at(agent,L0)` -> `at(agent,Location)`
- `with(X)` -> `with(X)`
- `office(L)` -> `office(Location)`

Effect atoms (targets at t+1; + add, - delete):

- `+delivered(X)` -> `delivered(X)`
- `+with(office)` -> no node
- `+at(agent,L)` -> `at(agent,Location)`
- `-with(X)` -> `with(X)`
- `-at(agent,L0)` -> `at(agent,Location)`

Matched no node in scope: `+with(office)`

DBN (target <- parents; every other target has no parents):

- `at(agent,Location)'` <- `action`, `at(agent,Location)`, `office(Location)`, `with(X)`
- `delivered(X)'` <- `action`, `at(agent,Location)`, `office(Location)`, `with(X)`
- `with(X)'` <- `action`, `at(agent,Location)`, `office(Location)`, `with(X)`
- R_o <- `action`, `at(agent,Location)`, `office(Location)`, `with(X)`
- beta_o <- `action`, `at(agent,Location)`, `office(Location)`, `with(X)`

Kept (unrolled from R_o, beta_o): `at(agent,Location)`, `with(X)`

### boxworld `pick_key`

Precondition atoms (parents):

- `at(K,C)` -> `at(K,Location)`
- `not locked(K)` -> `locked(K)`
- `not own(K)` -> `own(K)`

Effect atoms (targets at t+1; + add, - delete):

- `+own(K)` -> `own(K)`
- `-at(K,C)` -> `at(K,Location)`

DBN (target <- parents; every other target has no parents):

- `at(K,Location)'` <- `action`, `at(K,Location)`, `locked(K)`, `own(K)`
- `own(K)'` <- `action`, `at(K,Location)`, `locked(K)`, `own(K)`
- R_o <- `action`, `at(K,Location)`, `locked(K)`, `own(K)`
- beta_o <- `action`, `at(K,Location)`, `locked(K)`, `own(K)`

Kept (unrolled from R_o, beta_o): `at(K,Location)`, `locked(K)`, `own(K)`

### boxworld `unlock`

Precondition atoms (parents):

- `at(L,C)` -> `at(L,Location)`
- `inside(L,K)` -> `inside(L,Key)`
- `color(L,Col)` -> `color(L,Sensed)`
- `own(K2)` -> `own(Key)`
- `color(K2,Col)` -> `color(Key,Sensed)`

Effect atoms (targets at t+1; + add, - delete):

- `+open(L)` -> `open(L)`
- `-at(L,C)` -> `at(L,Location)`
- `-own(K2)` -> `own(Key)`
- `-locked(K)` -> `locked(Key)`

DBN (target <- parents; every other target has no parents):

- `at(L,Location)'` <- `action`, `at(L,Location)`, `color(Key,Sensed)`, `color(L,Sensed)`, `inside(L,Key)`, `own(Key)`
- `locked(Key)'` <- `action`, `at(L,Location)`, `color(Key,Sensed)`, `color(L,Sensed)`, `inside(L,Key)`, `own(Key)`
- `open(L)'` <- `action`, `at(L,Location)`, `color(Key,Sensed)`, `color(L,Sensed)`, `inside(L,Key)`, `own(Key)`
- `own(Key)'` <- `action`, `at(L,Location)`, `color(Key,Sensed)`, `color(L,Sensed)`, `inside(L,Key)`, `own(Key)`
- R_o <- `action`, `at(L,Location)`, `color(Key,Sensed)`, `color(L,Sensed)`, `inside(L,Key)`, `own(Key)`
- beta_o <- `action`, `at(L,Location)`, `color(Key,Sensed)`, `color(L,Sensed)`, `inside(L,Key)`, `own(Key)`

Kept (unrolled from R_o, beta_o): `at(L,Location)`, `color(Key,Sensed)`, `color(L,Sensed)`, `inside(L,Key)`, `own(Key)`
