# Ungrounded actions and the limits of role-local abstraction

Status: working note. The statements below are arguments, not finished proofs; each is
followed by what was measured. Where a statement has only been argued and not checked, it
says so.

Scope: a case study of one domain, Taxi with several passengers, with definitions general
enough to restate for other domains. Office World has not been examined (plan step B2).

## 1. Setting and definitions

A subtask is an operator instance `o(c)`, for example `pickup(p2)`, together with:

- its **scope**: the states in which its precondition holds;
- its **termination**: completion (the operator's termination condition holds) and, when the
  executor option is on, **failure** (the precondition no longer holds and the operator has
  not completed);
- its **reward**: the environment reward plus a terminal reward `tR` on completion and `-tR`
  on failure (or a fixed step cost in place of the environment reward: the "intrinsic"
  option).

A **node** is a lifted atom pattern seen from the operator. It is a *role* node if it is about
the operator's own objects (`at(P,Location)`), an *other* node if it is about any other object
of the same type (`at(Q,Location)`), and *global* otherwise (`at(taxi,Location)`).

An abstraction is a set of kept nodes; the **key** of a state is the set of its atoms that
match a kept node, with the operator's objects renamed to their roles.

- **Role-local abstraction.** One that keeps no other node.
- **Model-irrelevant** (for a subtask). For every two in-scope states with the same key and
  every primitive action: the same subtask reward, the same ending (continues, completes,
  fails), and, when the subtask continues, the same next key.
- **Policy-preserving** (for a subtask). Acting greedily on the optimal values of the
  abstract problem is optimal in the ground subtask. Model-irrelevance implies this; the
  converse does not hold.
- **Ungrounded action.** A primitive action whose effect can fall on an object that is not an
  argument of the running operator. Taxi's `pickup` takes no argument: it boards whichever
  waiting passenger is on the taxi's cell (the lowest-numbered, if several).
- **Exception.** A violation of model-irrelevance whose two states differ only in other nodes
  and whose two steps differ in their effect on other objects. In Taxi under `pickup(P)`:
  `away` if the taxi is not on P's cell, `tie` if it is.
- **Model-irrelevant outside the exception set.** Every violation is an exception.

## 2. Impossibility

**Statement.** If an ungrounded action can take effect on another object in some in-scope
state, no role-local abstraction is model-irrelevant for that subtask.

**Argument.** Take an in-scope state `s` in which the action lands on another object `q`, and
the state `s'` obtained by moving `q` out of the action's reach. The two differ only in atoms
about `q`, so every role-local abstraction gives them the same key. The action changes atoms
about `q` in `s` and not in `s'`. If the subtask reward or ending depends on that (in Taxi:
+10 for a boarding against -1 for an illegal pickup, and failure against continuation), the
pair is a violation.

**How large a model-irrelevant key must be.** With failure termination, the outcome of the
ungrounded action in a given cell depends only on whether some other passenger is waiting
there. Next keys must be predictable too, so the key has to hold the set of cells on which
another passenger waits. Passengers wait only at depots, so that set has at most `2^D` values
(`D` depots; 16 in Taxi), whatever the number of passengers. A "nearest other passenger"
summary is not enough with three or more passengers: after a move a different passenger can
become the nearest, so the next key is not determined by the current one.

**Measured.**

- The hand-written D-FOCI key has 12 violating cells of 1320 for `pickup(P)` (two passengers,
  `eight` layout), found by exhaustive enumeration (`results/taxi_ground/README.md`).
- The automatic loop, told to fix exceptions too, adds `at(Q,Location)` and `delivered(Q)` and
  ends with no violation; it prunes `dest(Q,Location)` and finds `in(Q,taxi)` constant in
  scope (`tests/test_acceptance_taxi.py`, R4). `delivered(Q)` is needed beside `at(Q,Location)`
  because a delivered passenger still has an `at` atom but cannot board.
- Not yet measured: the size ratio between this key and D-FOCI's for 2, 3 and 4 passengers
  with names erased (`results/taxi_refine/`, runs in progress when this was written).

## 3. Localisation: what failure termination buys

**Statement.** With failure on precondition break, and a precondition that excludes the
states reached by a wrong-object step (in Taxi: "no one is in the taxi"), the subtask never
runs outside its scope, and what a model-irrelevant key needs about other objects is limited
to what decides whether the ungrounded action lands on one of them.

**Argument.** A wrong-object step breaks the precondition, so the subtask ends on that step.
Nothing that happens afterwards (in Taxi: where the wrong passenger wants to go) reaches the
subtask's learner.

**Measured.**

- With failure termination the violating cells counted over all reachable states equal those
  counted in scope (12 and 12). Without it they differ (12 in scope, 32 reachable under the
  environment reward; 0 and 4 under the intrinsic reward): the subtask does run on outside
  its scope.
- A caveat found by experiment: the sampling verifier tests in-scope states only, so without
  failure termination it reports the same kept set as with it and does not see what goes
  wrong after a wrong pickup (acceptance test R8). Failure termination is what makes "the
  precondition is the scope" an honest description of where the learner acts.
- This depends on the precondition mentioning other objects. Office World's operators have
  no such precondition, so the same switch would do nothing there (plan, B2).

## 4. Harmlessness of exceptions

**Statement (Taxi, `pickup(P)`, two passengers).** With failure on precondition break, no
`away` exception action is optimal for the subtask, under either subtask reward; acting
greedily on the D-FOCI key is optimal in every state from which the subtask can be completed.
Without failure termination, under the environment reward, every `away` exception action is
optimal and the greedy policy on the key is not.

**Why.** Under the environment reward a wrong pickup pays +10. If the subtask simply
continues, that is free reward. If the subtask fails with `-tR`, the net is `10 - tR`, at most
about 0 for `tR >= 10`, against a positive value for driving to P.

**Measured** (exact, `results/taxi_ground/README.md`):

| subtask reward | failure termination | `away` pairs optimal | smallest margin | greedy policy on the key optimal |
|---|---|---|---|---|
| environment | no (today's default) | 108 of 108 | 0 | no |
| environment | yes, `tR` 10, 11, 20 | 0 of 108 | 1.26, 1.27, 1.35 | yes |
| intrinsic | yes, `tR` 11 | 0 of 108 | 0.18 | yes |

The first row is a statement about the subtask as RePReL defines it by default, not about the
abstraction: with the full state as key the same action would be optimal.

**The `tie` case.** With shared pickup depots, `pickup(p2)` has 36 `tie` pairs: the taxi is on
p2's cell and p1, also waiting there, boards. None is counted as optimal because in those
states `pickup(p2)` cannot be completed at all. The cost is elsewhere: the correct action,
pickup on P's cell, shares a (key, action) cell with them, so its learned value mixes success
and failure (margin 0). Two set-ups remove the case, and neither is a property of the
abstraction:

- distinct pickup depots (no two passengers wait on one cell);
- a planner that serves passengers in ascending number, with lowest-number boarding (the
  original RePReL and this repository): when `pickup(p2)` runs, `p1` is already delivered.

**Not shown.** More than two passengers (the exact solver was run for two); optimality for the
whole task as opposed to the subtask; Office World.

## 5. Convergence of the refinement loop

**Statement.** Given a verifier that finds every violation of the kind the policy acts on,
the add-and-prune loop ends at a kept set that (a) has no such violation and (b) is minimal in
the sense that no single node can be removed without creating one.

**Argument.** (a) Each add step adds at least one of finitely many nodes, and a counterexample
blames only hidden nodes, so the add phase ends with no acted-on violation. (b) Pruning passes
repeat until a whole pass removes nothing.

**What the statement does not give.**

- *Uniqueness.* Two nodes that always change together are interchangeable; different pruning
  orders can keep different ones. The loop runs at least three orders and reports whether the
  resulting sets, and the partitions they induce, agree.
- *A global minimum.* Single-node minimality only.
- *Joint causes.* A violation that needs two nodes to change together adds both. Nodes coupled
  by legality (a passenger's cell and its delivered flag) cannot be separated by attribution
  and are added together, then pruned individually if one is idle.
- *Completeness of the verifier.* The verifier samples. A node is dropped only if the 95%
  upper bound on its ordinary-violation rate is at most 1% (about 300 clean pairs), or it
  cannot vary in scope. That is a statistical statement relative to how states are sampled.

**Measured.** On Taxi (`five` layout, two to four passengers) the loop ends at
`{at(taxi,Location), at(P,Location)}` for `pickup(P)` from the empty set and from the full
set, and at `{at(taxi,Location), dest(P,Location)}` for `drop(P)`; both induce the same
partition of the explored states as the hand-written D-FOCI. `in(P,taxi)` and `delivered(P)`,
which D-FOCI lists, are constant within the operators' scopes and are pruned for that reason.
On the synthetic domains the loop recovers the planted sets, including the interchangeable
and the joint-cause cases.

## 6. LLM-driven refinement

The method under study replaces the add phase by an LLM that is shown counterexamples and
adds DBN edges (add-only). With recorded responses the loop behaves as intended on Taxi and on
the synthetic domains (`tests/test_acceptance_taxi.py`, L1 to L3; `tests/test_llm_refine.py`).
**No real LLM has been called**: no endpoint was configured when this was written, so there is
no evidence yet about how an LLM compares with the automatic baseline.

## 7. Assumptions not proved here

- Convergence of tabular Q-learning for each operator's learner, although the states it sees
  depend on the other learners' changing policies.
- Determinism of the domain (checked by the verifier, which refuses a stochastic one).
- That the adapter's legal-state check is right. It is the main entry point of domain
  knowledge; for Taxi it is listed in `reprel/domains/taxi_adapter.py`.

## 8. Related work

Not written. The plan asks for this paragraph only after a literature check, which has not
been done. Candidates to check, from memory and unverified: the state-abstraction hierarchy of
Li, Walsh and Littman (2006) for the terms model-irrelevant and policy-preserving;
bisimulation and MDP homomorphisms (Givan, Dean and Greig; Ravindran and Barto); the options
framework for initiation and termination sets (Sutton, Precup and Singh); Dietterich's MAXQ
conditions for safe state abstraction and the notion of recursive optimality, which is the
closest to "optimal for the subtask"; and counterexample-guided abstraction refinement.
