# Baseline refinement loop on Taxi

Plan step B1d. The automatic add-and-prune loop (`reprel/verification/refine.py`) run on Taxi
with the settings of `reprel/configs/taxi_verify.yaml`: `eight` layout, a subtask fails when
its precondition breaks, terminal reward 11 (failure pays -11), distinct pickup depots unless
stated, 600 pairs per verifier call, seed 0.

Command: `bash scripts/run_taxi_refine.sh`. Each folder holds `refine.json` (every step, the
counterexamples left, the cost), `feedback.txt`, `<operator>.kept.yaml` and `logs/`.

"Keys" is the number of distinct keys among the explored states of the operator, for the
final kept set. "Left alone" counts stored counterexamples the policy does not act on.

## Policy `never` (wrong-pickup violations are reported, not fixed)

| run | start | final kept set | keys | left alone | passed | verifier calls | simulator steps |
|---|---|---|---|---|---|---|---|
| pickup, 2 passengers | empty | `at(taxi,Location)`, `at(P,Location)` | 220 | 10 | yes | 6 | 128,656 |
| pickup, 2 passengers | LLM-built DBN | same | 220 | 10 | yes | 4 | 119,525 |
| pickup, 2 passengers | all nodes | same | 220 | 10 | yes | 28 | 189,591 |
| pickup, 3 passengers | empty | same | 220 | 4 | yes | 6 | 129,979 |
| drop, 2 passengers | empty | `at(taxi,Location)`, `dest(P,Location)` | 220 | 0 | yes | 6 | 128,256 |
| drop, 2 passengers | hand-written DBN | same | 220 | 0 | yes | 8 | 133,450 |
| drop, 2 passengers | all nodes | same | 220 | 0 | yes | 30 | 185,574 |

About 99,000 of the simulator steps of every run are the shared exploration (100 episodes of
random play); the rest is testing. Attribution costs a few hundred steps.

- From all three starts the loop ends at the same set, and all pruning orders agree.
- The set is the hand-written D-FOCI one without `in(P,taxi)` and `delivered(P)`, which are
  constant while the operator runs. The partition of the explored states is the same as
  D-FOCI's (checked on the `five` layout by `tests/test_acceptance_taxi.py`).
- For `pickup` what is left alone are wrong-pickup violations only; for `drop` nothing.
- Starting from the DBN is the cheapest start, starting from everything the dearest
  (about 1.6 times the steps of the DBN start). These are single runs with one seed; the
  comparison over five seeds is the cross-domain experiment, which has not been run.
- `pickup` from the DBN start uses the first LLM response, written for an older prompt;
  `drop` uses a hand-written DBN. Neither is a fresh LLM answer.

## Policy `always` (wrong-pickup violations are fixed too)

| run | other passengers in the key | final kept set, beyond the two above | keys | ratio to 220 | passed | orders agree |
|---|---|---|---|---|---|---|
| 2 passengers | by name | `at(Q,Location)`, `delivered(Q)` | 1507 | 6.9 | yes | no |
| 2 passengers | names erased | `at(Q,Location)`, `delivered(Q)` | 1293 | 5.9 | yes | yes |
| 3 passengers | names erased | `at(Q,Location)`, `delivered(Q)` | 1390 | 6.3 | yes | yes |
| 4 passengers | names erased | `at(Q,Location)`, `delivered(Q)` | 579 | 2.6 | yes | yes |
| 3 passengers, shared depots | names erased | `at(Q,Location)`, `delivered(Q)`, `dest(Q,Location)` | 3952 | 18.0 | yes | yes |

- With failure termination, what a violation-free key needs about other passengers is where
  they are and whether they are delivered. `in(Q,taxi)` is never needed, and with distinct
  depots neither is `dest(Q,Location)`.
- With names erased and distinct depots the key count does not grow with the number of
  passengers (5.9, 6.3 and 2.6 times D-FOCI's for 2, 3 and 4 passengers). The counts are of
  keys seen in exploration, not of all possible keys, which is why four passengers, who occupy
  all four depots, show fewer.
- With shared depots (three passengers) the loop also keeps `dest(Q,Location)` and the key
  count is 18 times D-FOCI's. I have not worked out why the destination becomes necessary
  there; it is reported as observed.
- With other passengers kept by name (two passengers), different pruning orders ended at
  different sets that also partition the states differently. The table shows the result for
  generation order; the others are in `p2_pickup_empty_always/refine.json`.
- In two of these runs the first, broad sample did not show the `delivered(Q)` violation at
  all; it was found by the focused check that the loop now runs before leaving the add
  phase. Without that check those runs ended one node short.

## Limits

One seed per run; "passed" is the verifier's statistical rule (at most a 1% violation rate at
95% confidence per hidden node, relative to how states are sampled), not a proof. The exact
check for two passengers is in `results/taxi_ground/`.
