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

| run | other passengers in the key | final kept set, beyond the two above | keys | ratio to 220 | passed | pruning orders discarded by the final check | verifier calls | simulator steps |
|---|---|---|---|---|---|---|---|---|
| 2 passengers | by name | `at(Q,Location)`, `delivered(Q)` | 1507 | 6.9 | yes | `reverse`, `shuffle_1` | 21 | 201,161 |
| 2 passengers | names erased | `at(Q,Location)`, `delivered(Q)` | 1293 | 5.9 | yes | none | 15 | 182,105 |
| 3 passengers | names erased | `at(Q,Location)`, `delivered(Q)` | 1390 | 6.3 | yes | none | 10 | 156,910 |
| 4 passengers | names erased | `at(Q,Location)`, `delivered(Q)` | 579 | 2.6 | yes | none | 11 | 161,754 |
| 3 passengers, shared depots | names erased | `at(Q,Location)`, `delivered(Q)`, `dest(Q,Location)` | 3952 | 18.0 | yes | none | 11 | 164,869 |

- With failure termination, what a violation-free key needs about other passengers is where
  they are and whether they are delivered. `in(Q,taxi)` is never needed, and with distinct
  depots neither is `dest(Q,Location)`.
- With names erased and distinct depots the key count does not grow with the number of
  passengers (5.9, 6.3 and 2.6 times D-FOCI's for 2, 3 and 4 passengers). The counts are of
  keys seen in exploration, not of all possible keys, which is why four passengers, who occupy
  all four depots, show fewer.
- With shared depots (three passengers) the loop also keeps `dest(Q,Location)` and the key
  count is 18 times D-FOCI's. Every counterexample behind that decision blames
  `delivered(Q)` and `dest(Q,Location)` together and is marked not minimal: attribution could
  not separate the two, because a delivered passenger must stand on its destination. Whether
  the destination is needed by itself is therefore not established.
- With other passengers kept by name (two passengers), the orders `reverse` and `shuffle_1`
  pruned `delivered(Q)` as "fixed": while `at(Q,Location)` and `dest(Q,Location)` are both
  kept, no legal state differs in that flag alone. They then pruned `dest(Q,Location)` and
  ended one node short. Since the rerun of this table every order's result gets the final
  check; both sets failed it (4 unresolved counterexamples each) and were discarded. The
  reported set is the generation order's. An earlier version of this file said the orders
  "ended at different sets"; that was a wrong prune that went unchecked, not two valid
  answers.
- In two of these runs the first, broad sample did not show the `delivered(Q)` violation at
  all; it was found by the focused check that the loop now runs before leaving the add
  phase. Without that check those runs ended one node short.

## Over verifier seeds 0 to 4 (policy `never`)

`bash scripts/run_taxi_refine_seeds.sh`, then `uv run python scripts/summarise_taxi_refine_seeds.py`
(table also in `seed_sweep.md`; the 60 run folders are in `outputs/taxi_refine_seeds/`, which
is not in the repository). The verifier seed changes the explored states, the sampled pairs
and the shuffled pruning order.

| passengers | operator | start | verifier calls: mean (min to max) | simulator steps: mean (min to max) | passed | final kept set | same set for all seeds | orders discarded |
|---|---|---|---|---|---|---|---|---|
| 2 | pickup | empty | 7.0 (7 to 7) | 134,586 (133,811 to 135,805) | 5 of 5 | at(P,Location), at(taxi,Location) [seeds [0, 1, 2, 3, 4]] | yes | none |
| 2 | pickup | dbn | 5.0 (5 to 5) | 125,493 (124,747 to 126,704) | 5 of 5 | at(P,Location), at(taxi,Location) [seeds [0, 1, 2, 3, 4]] | yes | none |
| 2 | pickup | all | 28.2 (27 to 30) | 191,178 (183,816 to 200,753) | 5 of 5 | at(P,Location), at(taxi,Location) [seeds [0, 1, 2, 3, 4]] | yes | none |
| 2 | drop | empty | 7.0 (7 to 7) | 133,818 (132,996 to 135,033) | 5 of 5 | at(taxi,Location), dest(P,Location) [seeds [0, 1, 2, 3, 4]] | yes | none |
| 2 | drop | dbn | 9.0 (9 to 9) | 138,986 (138,141 to 140,192) | 5 of 5 | at(taxi,Location), dest(P,Location) [seeds [0, 1, 2, 3, 4]] | yes | none |
| 2 | drop | all | 29.6 (28 to 30) | 181,164 (174,988 to 185,574) | 5 of 5 | at(taxi,Location), dest(P,Location) [seeds [0, 1, 2, 3, 4]] | yes | none |
| 3 | pickup | empty | 7.0 (7 to 7) | 135,817 (135,579 to 136,336) | 5 of 5 | at(P,Location), at(taxi,Location) [seeds [0, 1, 2, 3, 4]] | yes | none |
| 3 | pickup | dbn | 5.0 (5 to 5) | 126,700 (126,486 to 127,232) | 5 of 5 | at(P,Location), at(taxi,Location) [seeds [0, 1, 2, 3, 4]] | yes | none |
| 3 | pickup | all | 28.2 (27 to 30) | 192,646 (184,442 to 201,466) | 5 of 5 | at(P,Location), at(taxi,Location) [seeds [0, 1, 2, 3, 4]] | yes | none |
| 3 | drop | empty | 7.0 (7 to 7) | 134,422 (133,834 to 134,822) | 5 of 5 | at(taxi,Location), dest(P,Location) [seeds [0, 1, 2, 3, 4]] | yes | none |
| 3 | drop | dbn | 9.0 (9 to 9) | 139,701 (139,035 to 140,077) | 5 of 5 | at(taxi,Location), dest(P,Location) [seeds [0, 1, 2, 3, 4]] | yes | none |
| 3 | drop | all | 29.6 (28 to 30) | 179,530 (173,069 to 184,284) | 5 of 5 | at(taxi,Location), dest(P,Location) [seeds [0, 1, 2, 3, 4]] | yes | none |

- The final set is the same for every seed, start and number of passengers, every run met
  the pass rule, and no pruning order was discarded.
- Cost by start: for `pickup` the DBN start is cheapest (5 calls), then nothing (7), then
  everything (27 to 30). For `drop` the DBN start (9 calls) costs more than starting from
  nothing (7): the hand-written drop DBN keeps nodes that then have to be pruned.
- About 100,000 steps of every run are exploration, so simulator steps differ far less
  between starts than verifier calls do.
- Each run here makes one verifier call more than the single-seed `never` table above (7
  against 6, 5 against 4). Those earlier runs were made before the loop got its focused check
  at the end of the add phase; that check accounts for the extra call. The table above was
  not rerun.

## Limits

One seed per run; "passed" is the verifier's statistical rule (at most a 1% violation rate at
95% confidence per hidden node, relative to how states are sampled), not a proof. The exact
check for two passengers is in `results/taxi_ground/`.
