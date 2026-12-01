# Verification transfer: the 2-passenger kept sets tested with more passengers

The sets the baseline loop ends at with two passengers (policy `never`) were tested, without
any change, with 3, 4 and 5 passengers:

- `pickup`: `at(taxi,Location)`, `at(P,Location)`
- `drop`: `at(taxi,Location)`, `dest(P,Location)`

Settings of `reprel/configs/taxi_verify.yaml` (`eight` layout, failure on precondition break,
terminal reward 11, 600 pairs per verifier call). Each test is one unfocused verifier call
plus one focused call per thinly sampled hidden node, then the loop's pass rule; it is run
with verifier seed 0 and with the held-out seed 10007.

```bash
uv run python scripts/check_kept_set.py --config reprel/configs/taxi_verify.yaml \
    --operator pickup --kept "at(taxi,Location)" "at(P,Location)" --policy never \
    --out outputs/taxi_transfer/p3_pickup --set domain.num_passengers=3
```

The layout has four depots, so 5 passengers cannot start on distinct depots (the domain
refuses). 5 passengers were therefore run with shared depots (`domain.distinct_pickups=false`),
and 3 and 4 were run both ways.

| passengers | depots | operator | seed 0 | seed 10007 | violations found (all exceptions), seed 0 / 10007 |
|---|---|---|---|---|---|
| 3 | distinct | pickup | passed | passed | 4 / 9 |
| 3 | distinct | drop | passed | passed | 0 / 0 |
| 4 | distinct | pickup | passed | passed | 1 / 3 |
| 4 | distinct | drop | passed | passed | 0 / 0 |
| 5 | distinct | both | not possible (4 depots) | | |
| 3 | shared | pickup | passed | passed | 15 / 4 |
| 3 | shared | drop | passed | passed | 0 / 0 |
| 4 | shared | pickup | passed | passed | 16 / 9 |
| 4 | shared | drop | passed | passed | 0 / 0 |
| 5 | shared | pickup | passed | passed | 12 / 1 |
| 5 | shared | drop | passed | passed | 0 / 0 |

"Passed" is the rule under policy `never`: no violation outside the exception set, and
sufficient evidence for every hidden node. The `pickup` set still has wrong-pickup
violations at every size; they are counted and left alone, as with two passengers. One
unfocused call tests 600 pairs, so this is the same statistical statement as for two
passengers, not a proof. Per-run details are in `<run>/check.json` and `<run>/logs/`.
