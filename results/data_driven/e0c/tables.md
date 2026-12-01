# E0c tables

Run under the new rule: git hash `1cce62f`; `uv run python scripts/data_driven_e0b.py --out results/data_driven/e0c --old-truth results/data_driven/e0c/truth/truth.json --workers 11 --seeds 10 --only grabber_distinct grabber_shared --on-cell required`; seeds 0-9; sizes [100, 300, 1000, 3000, 10000]; 1000 permutations; 5 draws; wall time 68.5 s. Reference (old rule): a rerun of E0b with `--on-cell any` on this machine (see README, section 7).

## Verdicts

- R1 HELD: 600 checks of distinct get; 0 on one side only, 0 with another verdict, 0 answer-key fields differ; 0 records differ in some field (p-values included).
- R2 HELD: 0 exceptions.
- R3 HELD: 0 blames on reward or done; unexplained conflicts on reward and on done in every run at n = 10000: yes.

## Table 1. Answer key under the two rules (in scope)

| setting | fields that differ | `others:on_agent_cell` constant (old / new) |
|---|---|---|
| grabber_distinct/get/fail=False/in_scope | none | no / no |
| grabber_distinct/get/fail=True/in_scope | none | no / no |
| grabber_distinct/put/fail=False/in_scope | parents, extended_parents, constant, not_a_function, never_alone | no / yes |
| grabber_distinct/put/fail=True/in_scope | parents, extended_parents, constant, not_a_function, never_alone | no / yes |
| grabber_shared/get/fail=False/in_scope | parents, extended_parents | no / no |
| grabber_shared/get/fail=True/in_scope | parents, extended_parents | no / no |
| grabber_shared/put/fail=False/in_scope | parents, extended_parents, constant, not_a_function, never_alone | no / yes |
| grabber_shared/put/fail=True/in_scope | parents, extended_parents, constant, not_a_function, never_alone | no / yes |

## Table 2. Checks and verdicts against E0b (old rule, rerun on this machine)

| domain | operator | checks | on one side only | other verdict | parts that differ (checks) | records not equal in every field |
|---|---|---|---|---|---|---|
| grabber_distinct | get | 600 | 0 | 0 | none | 0 |
| grabber_distinct | put | 300 | 100 | 170 | e0: blames: 48; e0: coverage: 170; e0: status: 170; e0b: blames: 48; e0b: coverage: 170; e0b: status: 170 | 170 |
| grabber_shared | get | 600 | 0 | 497 | e0: blames: 362; e0: coverage: 172; e0: status: 4; e0: unexplained: 480; e0b: added: 334; e0b: blames: 90; e0b: coverage: 172; e0b: rule: 90; e0b: status: 15; e0b: unexplained: 480 | 583 |
| grabber_shared | put | 300 | 100 | 176 | e0: blames: 52; e0: coverage: 174; e0: status: 174; e0b: blames: 52; e0b: coverage: 174; e0b: status: 174 | 176 |

## Table 3. R2: `others:on_agent_cell` in `put`

| domain | checks | column masked | status `untested` | coverage 0 for every target | column kept | in a blame | run as added candidate | constant in the key |
|---|---|---|---|---|---|---|---|---|
| grabber_distinct | 200 x 2 variants | 400 | 400 | 400 | 0 | 0 | 0 | yes |
| grabber_shared | 200 x 2 variants | 400 | 400 | 400 | 0 | 0 | 0 | yes |

## Table 4. R3: `grabber_shared` `get`, true parents, `E0b` rule

| failure | n | runs | with unexplained conflicts on reward | on done | exact blames on reward or done | blamed by the loop for reward or done |
|---|---|---|---|---|---|---|
| off | 100 | 10 | 9 | 9 | 0 | 0 |
| off | 300 | 10 | 9 | 9 | 0 | 0 |
| off | 1000 | 10 | 10 | 10 | 0 | 0 |
| off | 3000 | 10 | 10 | 10 | 0 | 0 |
| off | 10000 | 10 | 10 | 10 | 0 | 0 |
| on | 100 | 10 | 9 | 9 | 0 | 0 |
| on | 300 | 10 | 9 | 9 | 0 | 0 |
| on | 1000 | 10 | 10 | 10 | 0 | 0 |
| on | 3000 | 10 | 10 | 10 | 0 | 0 |
| on | 10000 | 10 | 10 | 10 | 0 | 0 |
