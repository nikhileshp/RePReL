# Taxi pickup(P): proposer rerun (Dec 14), to reduce the Q* error left by the drop

Starting point: drop of at(Q), dest(Q) -> at(P), at(taxi). It keeps the optimal action
everywhere (0% lost) but merges states whose Q* differ (5.1% of states, gap up to 20.4):
7 conflict groups (100 rows) where pickup gives R -0.1/continues vs -11.1/fails.

Change from rounds r1-r3 (taxi_haiku/): the proposer may READ a new grouped input,
others(Q) = sorted multiset of (cell, destination, delivered) per other passenger
(reprel/forge/proposer/grouped.py). r1-r3 only had at(Q) and dest(Q) as separate sorted
lists, so it could not tell which passenger on the taxi's cell was already delivered.
The prompt shows 5 of the conflicting pairs (value_pairs.py) and does not name the answer.

- r4: Haiku (subagent, reasoning only) proposed wrong_pickup_here = "an undelivered passenger
  other than P stands on the taxi's cell". Code error: `next` not an allowed builtin.
- r5 (error fed back): same variable, fixed code. Accepted.

Results (r5_spec.json; check, step 2, exact audit):
- 2 values; 148 / 138 abstract states on the 3- / 4-passenger samples.
- Conflicting (R, beta) groups: 7 -> 0 (value_pairs.py).
- Step 2 with the new variable's own next value exempt (observed each step, as Box World's
  sensors): R, beta, at(P), at(taxi) have no counterexample; 229 abstract states.
  Without the exemption, refinement must add at(Q), delivered(Q) (grows): r5_step2.json.
- Exact audit ("TRIM fixed-size" row = this spec): 3 passengers 231 abstract states, 0% lost
  optimal action, 0% states with differing Q*, max gap 0 (D-FOCI: 5.1%, 20.4). 4 passengers:
  228 abstract states, 0%, 0 (D-FOCI 4.3%, 20.4).

Reproduce (repo root): uv run python reprel/forge/proposer/run_grouped.py check|audit|refine ...
