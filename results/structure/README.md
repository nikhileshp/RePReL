# Structure learning on Taxi (milestone 7)

Can the D-FOCI statements that the Taxi abstraction runs on be learned from exploration
data instead of transcribed from the paper's Table 1? This directory holds the learned specs,
their comparison with the hand spec, and learning curves of RePReL running on each.

## 1. Setup

**Data.** `reprel/configs/taxi_explore.yaml`: 2-passenger Taxi, `eight` layout, 200 episodes
of up to 1000 steps, a uniform random policy inside each planned subtask, replanning after 50
steps in one subtask. At every visited state the outcome of every other action is logged too
(`branch_all_actions`), because a random walk alone never performs `dropoff` at the destination:
in trajectory-only logs of 12 to 36 episodes the `delivered` literal never changed once, and the
drop statement would have had no data. The log has 1,188,828 transitions (10 of the 200
episodes delivered both passengers). The script streams it, drops duplicate rows, and samples at
most 4000 distinct examples per (operator, action) context, 48,000 in all.

**Learner** (`reprel/structure`). A transition under operator `o(args)` and action `a` is lifted
with the operator's roles and the action's arguments bound to variables. For each target (a
lifted changed-atom pattern, or the reward) the learner seeds a rule from an example with a
non-default label (the most common label needs no rule), using the depth-2 deictic
neighbourhood of the bound objects (an object is introduced only when it is uniquely determined
by already reached ones), then drops preconditions while every covered example keeps the rule's
label and the seed stays covered. This is the deterministic case of the rule search of Pasula,
Zettlemoyer and Kaelbling (2007). Each rule becomes one statement: influences are its
preconditions plus the action atom, the target is its effect; termination parents are copied from
the planner's operators. Two options reproduce what the hand spec assumes: `--min-purity 0.9`
tolerates up to 10% deviating examples per rule (the noisy learner's noise outcome), and
`--ignore-role-types` never introduces objects of a role's type, i.e. other passengers.

**Comparison** (`reprel/structure/compare.py`). Two views against `reprel/dfoci/taxi.yaml`:
statement edges `(scope, target predicate, influence predicate)`, and the per-operator relevant
sets the abstraction keys on (`DFOCISpec.relevant_literals`, variables canonicalised per
literal). Precision is the fraction of learned items that are in the hand spec, recall the
fraction of hand items that were learned.

## 2. Exact structure (`reprel/dfoci/taxi_learned.yaml`)

15 statements from 48,000 examples, 9 conflict rules.

| view | precision | recall | learned only | hand only |
|---|---|---|---|---|
| edges | 0.26 | 0.64 | other-passenger rules under `pickup` (`at`, `in`, `delivered`, `R` targets), `dropoff` rules under `drop` for `at`, `in`, `R` | `R <- at, wall` (global), `drop: delivered <- delivered, in`, `drop: R <- delivered` |
| closure | 0.50 | 0.91 | | |

| operator | extra literals in the relevant set | missing literals |
|---|---|---|
| pickup | `at(V0,V1)`, `in(V0,taxi)`, `dest(V0,V1)`, `dest(P,V0)`, `not dest(P,V0)`, `not at(taxi,V0)`, `pickup()`, `dropoff()` | none |
| drop | `pickup()`, `dropoff()` | `in(P,taxi)` |

What the learner got exactly right: `at(taxi,·) <- at(taxi,L1), wall(L1,Dir), move(Dir)` as a
global statement (the only one learned identically in both operator slices and mentioning no
role), `pickup: in(P,taxi) <- at(P,L1), at(taxi,L1)`, and `drop: delivered(P) <- at(taxi,L1),
dest(P,L1)`. The `wall` literal survives because coverage is tested on lifted rules: without it
the move rule has two outcomes.

The differences, one by one:

- **Other passengers.** `_pickup` boards the lowest-index undelivered passenger at the taxi's
  cell. With two passengers the learner finds that `pickup(P)` can put a *different* passenger in
  the taxi (`in(Passenger0,taxi) <- at(Passenger1,L2), at(taxi,L2), ...`), can remove that
  passenger's `at`, and that `dropoff` during `pickup(P)` can deliver that passenger. These are
  true dynamics. The hand spec ignores them on purpose (its own comment: "pickup/drop rewards
  that depend on other passengers' positions are deliberately ignored; that is the approximation
  the abstraction makes").
- **9 conflicts.** When both passengers wait at the taxi's cell, which one boards depends on
  their index order, which no state atom encodes. Those seeds cannot be made pure at any depth;
  they are kept with the literals that affect their coverage and flagged `conflict`. The odd
  literals `dest(P,·)` and `not dest(P,·)` in the pickup set come from these rules.
- **`in(P,taxi)` on drop.** The planner only runs `drop(P)` while `P` is aboard, so `in(P,taxi)`
  is true in every example of the drop slice and nothing in the data can show that it matters.
  Leaving it out of the drop key loses nothing: it never varies within the subtask.
- **Reward.** The hand spec gives `R` the movement parents `at(taxi,L1), wall(L1,Dir)`. In this
  domain the step reward is a constant -0.1 for every move, so the learner finds no parent for
  it beyond the action. The pickup and drop rewards do have parents (`at(P,L1), at(taxi,L1)` and
  `at(taxi,L1), dest(P,L1)`), which the hand spec reduces to the termination literal.

## 3. The hand approximation, learned (`reprel/dfoci/taxi_learned_tolerant.yaml`)

`--min-purity 0.9 --ignore-role-types`: 6 statements, 0 conflicts, 121 of 48,000 examples left
to the default rule as noise (the other-passenger cases).

| view | precision | recall |
|---|---|---|
| edges | 0.29 | 0.50 |
| closure | 0.71 | 0.91 |

The pickup relevant set is now *equal* to the hand spec's over state predicates; the only extras
are the action atoms `pickup()` and `dropoff()`, which project nothing. Drop again lacks
`in(P,taxi)`. Purity tolerance alone (`--min-purity 0.95`, no role-type option) removes the 9
conflicts but changes nothing else: the other-passenger rules are pure and explain their
examples, so a noise tolerance has no reason to drop them, and the original NDR score (each
explained transition is worth about 18 nats against a 0.5 nat penalty per literal) would keep
them too. What makes the hand spec small is not noise tolerance but the decision to treat other
passengers as non-existent.

## 4. Data efficiency

Exact learner, first *n* episodes of the same log, cap 4000 examples per context:

| episodes | distinct examples | statements | conflicts | closure precision / recall | time |
|---|---|---|---|---|---|
| 25 | 11,238 | 13 | 6 | 0.50 / 0.91 | 65 s |
| 50 | 20,562 | 15 | 9 | 0.50 / 0.91 | 101 s |
| 100 | 35,412 | 15 | 9 | 0.50 / 0.91 | 155 s |
| 200 | 48,000 | 15 | 9 | 0.50 / 0.91 | 251 s |

The relevant sets are identical at every size: the structure is settled by 25 episodes (about
150k logged transitions). More data only adds the rarer two-passengers-at-one-depot conflicts.
Peak memory is 4.3 GB (the log is read by row group).

## 5. Learning curves: RePReL on the learned specs

2 passengers, 1.5M steps, 5 seeds, the protocol of `results/taxi` (`taxi_reprel_dfoci.yaml`,
`domain.num_passengers=2`, eval every 20k steps). `hand` is the committed M5 run; re-running the
hand spec on this branch reproduces it to the decimal, at both learning rates.

![](taxi_p2_hand_vs_learned_success.png) ![](taxi_p2_hand_vs_learned_return.png)

alpha = 0.1 (the M5 main setting):

| spec | steps to 90% success (median) | seeds reaching 90% | final success | final return |
|---|---|---|---|---|
| hand | 80k | 5 / 5 | 1.00 | 55.7 +/- 0.1 |
| learned, tolerant + roles ignored | 80k | 5 / 5 | 1.00 | 55.7 +/- 0.1 |
| learned, exact | not reached (median) | 2 / 5 | 0.80 +/- 0.15 | 12.9 +/- 26.4 |

alpha = 0.01 (the paper's value; `taxi_p2_hand_vs_learned_a001_*`):

| spec | steps to 90% success (median) | seeds reaching 90% | final success | final return |
|---|---|---|---|---|
| hand | 480k | 5 / 5 | 1.00 | 55.6 +/- 0.2 |
| learned, tolerant + roles ignored | 480k | 5 / 5 | 1.00 | 55.6 +/- 0.2 |
| learned, exact | not reached | 0 / 5 | 0.07 +/- 0.04 | -97.8 +/- 12.4 |

The tolerant learned spec is behaviourally identical to the hand spec: same keys on every
visited state, hence identical trajectories under identical seeds. The exact spec is a worse
abstraction for tabular RL, not a wrong one: its pickup key carries every passenger's position
(the `at(V0,V1)` pattern projects all `at` atoms), so the table grows with the number of
passengers again, which is precisely what the paper's abstraction was designed to avoid. Per
seed at alpha 0.1 the exact spec ends at success 0.9, 0.6, 1.0, 0.85, 0.65.

## 6. The reference NDR learner

`reprel/structure/external/ndr_adapter.py` bridges the logs to Tom Silver's implementation of
the noisy deictic rule learner (github.com/tomsilver/ndr, cloned into the gitignored
`third_party/`; `uv sync --extra external` adds PDDLGym). Two things limit the comparison:

- On full Taxi states PDDLGym's assignment search does not terminate in practical time: the
  reference learner's "nearby objects" step creates a deictic variable for every `wall` atom at
  the taxi's cell and the matching backtracks over all walls in the grid. The run was made with
  `--exclude wall`, so it cannot learn the wall influence at all.
- Its rules predict effects over referenced objects. The taxi's new cell after a move is a fresh
  object every time, so movement is noise to it and it learns no `at(taxi,·)` rule. It also has
  no reward target.

With 150 examples per context from the first 20 episodes (411 s): 5 statements, the pickup and
drop rules. `compare_ndr_vs_hand.md`: edge precision 0.25, recall 0.29. `compare_ndr_vs_own.md`
(against the tolerant spec): edge precision 0.81, recall 0.54; every edge it finds is one of
ours except that it writes the drop rule with `in(P,·)` as a precondition, and its pickup rule is
role-free (any passenger co-located with the taxi boards), i.e. the other-passenger rule of
section 2 without the role. Variable names in `outputs/structure/taxi_ndr.yaml` are recovered
from predicate signatures (the bridge gives every entity one PDDLGym type), so the lifted taxi
appears as `Object1` rather than the constant `taxi`.

## 7. Limits

- Deterministic domains only. Purity replaces the likelihood score; probabilistic effects would
  need outcome induction.
- Operator-sliced data cannot reveal literals that are invariant within a slice (`in(P,taxi)`
  for drop). They are also unnecessary for that operator's key.
- Static predicates stay in the structure only because coverage is lifted; a learner that scores
  ground state groups would find `wall` redundant given the taxi's cell and direction.
- Uniform random exploration had to be branched to see any drop; a domain with longer
  subtasks would need directed exploration.
- Office World and Box World are not run: their hand specs live on the unmerged M6 branch. The
  learner is domain-agnostic (`reprel/scripts/learn_structure.py --domain office` once the
  operator specs are registered in `reprel/scripts/common.py`).
