# Stage 0: the modular loop, and the reproduction gate

Domain type: deterministic (Taxi, `pickup`, 2 and 3 passengers, failure rule on, intrinsic
reward). No statistical test takes part in any decision of the new code.

## What was run

1. The rows of the 20 gate runs (seeds 1000 to 1009, 2 and 3 passengers) were collected
   again with `scripts/data_driven_e1b_rows.py`. They are in three folders, because of
   memory (see `STOPPED_JOBS.md`): `stage0/raw` (3 passengers, seeds 1000 to 1008),
   `stage0_p3_1009/raw` (3 passengers, seed 1009), `stage0_p2/raw` (2 passengers).
2. `scripts/dynabs_gate0.py` wrote `provenance.json`, `reference_nodes.json`, `gate0.json`
   and `gate0.md`.
3. `scripts/dynabs_hidden_rows.py` ran three of the logs again to record the out-of-scope
   part of every ground state, and applied the pair-level rule
   (`../stage0_hidden/labels.md`, `labels.json`; the earlier group-level labels are kept as
   `labels_group_rule.*`).
4. `scripts/dynabs_dest_key.py` wrote the 2-passenger answer key with shares
   (`../stage0_hidden/answer_key_dest_2.json`).

## The gate

Reference: the earlier loop (`run_waiting_loop`), unchanged, on the same rows, with only
node variables addable (`reference_nodes.json`). New code: `reprel.dynabs` with support
two, waiting on ties, no removal, a check every 1,000 steps, no edge check, and the earlier
rule that compares rows in scope only.

Compared 20, skipped 0. Same added variables, in the same order, at the same steps: 20.
The test is `tests/test_dynabs_gate0.py` (marker `acceptance`).

In 19 runs both add `dest(P,Location)`; in one (2 passengers, seed 1008) neither adds
anything. Without the summary variable, the conflicts it used to explain stay: 4 to 10
groups with support two are left with 2 passengers and 31 to 35 with 3, all labelled
unexplained.

### Provenance

Every gate log exists in one folder. The row arrays (`.npz`) of all 20 match the checksums
stored with the earlier experiment. The `.pkl` files (small tables and example states) do
not match byte for byte: they hold pickled sets, whose byte order depends on the process.
The earlier `.pkl` files are not on this machine, so their content could not be compared
directly. Indirect check: 72 of 75 stored loops of the earlier experiment (any start, summary
variables allowed) replay on the new rows with the same additions at the same steps.

The three that differ:

- `b_3_true_1009`, two starts: the stored addition was chosen by a statistical test. The
  new code takes no decision from a test and adds the same variable later, on direct evidence.
- `b_2_true_1001`, start `positive`: the same variables in the same order, the first one at
  step 7,000 in place of 9,000. The earlier loop counts the support of a group over its
  joint outcomes (reward, ending and next values together). The new code has one conflict
  per target, as specified; two joint outcomes that agree on a target fall on one side for
  that target, so its support can reach two earlier. The earlier loop, run again on the new
  rows, gives the stored 9,000. No gate run is affected.

### The expected failure in the gate test

`tests/test_dynabs_gate0.py` has 40 cases: 20 for the gate itself (all pass) and 20 that
replay the stored loops of the earlier experiment, hand-written start, summary variables
allowed, on the re-collected rows. Of the second 20, 19 pass and one is marked as an
expected failure:

- Case: `test_stored_records_replay_on_the_recollected_rows[3_passengers_seed_1009]`.
- Stored addition: `others:on_agent_cell` at step 23,000, recorded as `tested`: at that
  check no single variable had support two, and the earlier loop let an independence test
  choose among the tied variables.
- New code: adds `others:on_agent_cell` at step 33,000, when a single difference with
  support two names it. It takes no decision from a statistical test, so it cannot give
  the earlier step. The variable is the same; only the step differs.
- The case is not part of the gate: the gate allows node variables only, and there both
  loops add `dest(P,Location)` at step 15,000 for this run.

## The pair-level rule on three logs (3 passengers, seeds 1000 to 1002)

Start: taxi cell, passenger cell, passenger in taxi. Support two, as in the gate.

| | seed 1000 | seed 1001 | seed 1002 |
|---|---|---|---|
| edges added | none | none | none |
| groups unfixable in scope | 12 | 12 | 12 |
| equal to the answer key's violating groups | yes | yes | yes |
| in the log only / in the key only | none / none | none / none | none / none |
| open groups | 0 | 0 | 0 |
| tie constraints | none | none | none |
| pairs, summed over the two targets: proven / tie / hidden / unexplained | 0 / 0 / 2,430 / 1,202 | 0 / 0 / 2,596 / 1,378 | 0 / 0 / 2,488 / 1,164 |
| logged in-scope rows in those groups | 638 of 413,472 | 664 of 414,409 | 607 of 412,756 |

Under the earlier rule the same logs add `dest(P,Location)` and are left with 35, 35 and 31
groups.

## Violating groups and the share of ground states (answer key, 2 passengers)

| kept variables | groups | violating groups | in-scope ground states in a violating group |
|---|---|---|---|
| taxi cell, passenger cell, in taxi | 1,320 | 12 | 936 of 17,160 (5.5%) |
| the same and `dest(P,Location)` | 3,960 | 36 | 936 of 17,160 (5.5%) |
| every node variable | 3,960 | 36 | 936 of 17,160 (5.5%) |
| the first three and `others:on_agent_cell` (reference row) | 1,392 | 0 | 0 |

A ground state here is an (instance, state) pair. For 3 passengers the stored key gives 12
violating groups of 1,320 over 281,160 in-scope ground states; it does not hold the share,
and the key was not computed again (it did not fit in memory beside the collections).

## Proven vs measured

- Proven by test on these rows: the new evaluate and update give the earlier loop's
  additions on the 20 gate runs.
- Measured on the observed MDP only: the groups unfixable in scope on three logs equal the
  answer key's 12 violating groups. Reach was not measured again here.
- Not verified: the pair kinds `proven`, `tie` and `hidden` as decisions have not fired on
  Taxi data under the pair-level rule (hidden pairs are counted, no edge depends on them);
  they are covered by unit tests only. The cycle stop of the round loop has no test. No LLM
  call was made.
