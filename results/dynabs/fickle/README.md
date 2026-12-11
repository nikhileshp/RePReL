# Fickle Taxi: Experiment 1 with the stochastic refinement

Dietterich's (2000) Fickle Taxi:
- **slip:** `slip_prob` 0.2. A move goes where intended 80% of the time and to each perpendicular direction 10% of the time.
- **fickle:** `fickle_prob` 0.3. On the first move off the pickup cell, the passenger changes destination once, to another depot.

The refinement is `--refinement stochastic --epsilon 0.005`: Miller–Madow corrected CMI for additions and removals, with candidates ranked by penalised likelihood.

Each round uses 100,000 steps, with an offline warm start, followed by 100,000 steps of final training. There are 10 seeds (3000–3009) per start and per number of passengers. The three starts are:

| Code | Start |
|---|---|
| `1p` | the PDDL operators |
| `1d` | Claude Haiku's DBNs, from [`exp1/llm/claude-haiku-5-5-fickle`](../exp1/llm/claude-haiku-5-5-fickle) and prompts in `Generate/prompts/exp1_fickle` |
| `1g` | an empty model, with no removals |

## Files

| Path | Contents |
|---|---|
| `jobs_p1.txt`, `jobs_p2.txt` | Arguments to `scripts/dynabs_exp1.py`, one run per line. |
| `runs/*.json.gz` | Run records, gzipped: the per-group model-test detail makes them up to 21 MB each in plain JSON. Read them with `gzip.open`. |
| `logs/` | Run logs. |
| `replay_eps/` | Replays of the add/remove decisions on the stored rows at ε = 0.002 and 0.001, made by `scripts/dynabs_fickle_replay_eps.py`. `jobs.txt` lists the `RUN EPS` arguments. |
| `raw/` | The stored rows. Not in git: about 4 GB. |

## Results at ε = 0.005

Every run stopped because a round changed nothing.

| Start | Passengers | Rounds | Final success | Runs with success 0 | `dest-fixed(P)` → `dest(P)` in drop | Loop time each |
|---|---|---|---|---|---|---|
| `1p` | 1 | 3 | 1.0 in 10/10 | 0 | 0/10 | ~3.5 min |
| `1p` | 2 | 2 | 1.0 in 8/10, 0.95 in 2 | 0 | 0/10 | ~6.5 min |
| `1d` | 1 | 3–4 | 1.0 in 10/10 | 0 | 10/10 | ~16 min |
| `1d` | 2 | 3 | 1.0 in 9/10, 0.95 in 1 | 0 | 10/10 | 27–32 min |
| `1g` | 1 | 1–4 | 1.0 in 7/10 | 3 | 0/10 | 1–4 min |
| `1g` | 2 | 2–4 | 1.0 in 4/10, 0.95 in 2 | 4 | 0/10 | 3–9 min |

Each successful run reached a success rate of 0.9 within about 5,000 steps of final training. The `1g` failures come from an empty kept set in pickup or drop.

## Why `1p` and `1g` never add `dest-fixed(P)`

`scripts/dynabs_fickle_cmi_check.py` computes the CMI that the addition rule compares with ε. For `dest-fixed(P)` → `dest(P)` in drop, it is 0.0022–0.0030 in every round of the `1p` seeds checked (3000 and 3005), below ε = 0.005.

The dependence is strong where it holds but rare:
- the destination changes in about 1% of drop rows
- `dest-fixed(P)` is false in 2–6% of them

Averaged over all rows the CMI stays below ε, and more rows do not raise it. The Miller–Madow correction is not the cause: the corrected and plug-in values are equal. Also, `dest-fixed(P)` is never a compared target itself until it is kept (`targets_of` in `reprel/dynabs/epsilon.py`).

## Replays at a lower ε (1 passenger)

The replay at ε = 0.005 reproduces the recorded final DBNs.

**`1p`, edges gained over the recorded models** (out of 10 runs):

| Operator | Edge | ε = 0.002 | ε = 0.001 |
|---|---|---|---|
| drop | `dest-fixed(P)` → `dest(P)` | 10 | 10 |
| drop | `at(taxi)` → `dest(P)` | 9 | 10 |
| drop | `at(taxi)` → `dest-fixed(P)` | 10 | 10 |
| drop | `dest-fixed(P)` → `dest-fixed(P)` | 10 | 10 |
| drop | `dest(P)` → `at(taxi)` | 10 | 10 |
| pickup | `at(P)` → reward | 8 | 10 |
| pickup | `at(P)` → terminated | 8 | 10 |

No edge was lost. `dest(P)` → `at(taxi)` is not a dependency of the environment code and is still to be checked; the recorded ε = 0.005 pickup models already have it.

**`1g`, out of 10 runs:**

| | ε = 0.005 (recorded) | ε = 0.002 | ε = 0.001 |
|---|---|---|---|
| Complete pickup model | 8 | 10 | 10 |
| Non-empty drop model | 8 | 10 | 10 |
| `dest-fixed(P)` kept in drop | 0 | 8 | 10 |

Seeds 3000, 3006 and 3009, which failed at ε = 0.005, all have the correct kept sets at 0.002. Only the kept sets were compared for `1g`, not every edge.

**Caveat:** a replay reuses the rows the ε = 0.005 run logged. A real run at the lower ε would log different rows from round 1 on.
