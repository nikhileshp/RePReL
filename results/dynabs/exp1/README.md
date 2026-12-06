# Experiment 1: does the loop turn a starting DBN into an exact abstraction?

Domain type: deterministic (Taxi; toy domains Switches and Grabber). No statistical test
takes part in any decision. "Exact" here means model irrelevance: rows with the same
abstract state and action have the same reward, ending and next abstract state.

This file was started before any run. Section 1 (settings) and section 2 (predictions)
were written first; the results are added below them.

## 1. Settings, fixed before the runs

- Rule: pair-level, over the full ground state. Support one (one observed difference is a
  conflict). Edge check on. Certification off. Round limit 10.
- A round trains a fresh Q-learner on the current best DBN's abstraction and logs every
  step: 100,000 environment steps for Taxi, 10,000 for the toy domains. The log is
  evaluated as a whole at the end of the round.
- Taxi: layout `eight`, failure rule on, intrinsic reward (step cost -0.1, 11 on
  completion), alpha 0.1, gamma 0.99, share of random actions 0.75 falling to 0.01 over
  2,000 episodes, an evaluation of 20 episodes every 20,000 steps with 0.01 random actions.
  Operators `pickup` and `drop`. 1, 2 and 3 passengers.
- Toy domains: step cost -1, failure rule on, alpha 0.1, gamma 0.99, 0.3 random actions,
  an evaluation of 20 greedy episodes every 2,000 steps. Switches: `turn_on`. Grabber:
  `get`, `put`.
- Seeds 3000 to 3009 (condition 1e: 3000 to 3004). Round r of seed s trains with the
  generator of `[s, r]`; the final training run uses `[s, 1000]`.
- Every collection runs with `PYTHONHASHSEED=0`, one run per process.
- Starting DBNs of the file condition: `Generate/dbn/taxi` (the existing files) and, for
  the toy domains, new weak starts in `Generate/dbn/switches` and `Generate/dbn/grabber`
  (the reward, the ending and the termination variable depend on that variable and the
  action only).
- After the loop a fresh learner is trained on the final abstraction for the same number
  of steps. "Final greedy return" is its last evaluation; "steps to reach it" is the first
  evaluation at least as good. An evaluation is 20 episodes, so the first evaluation with
  success 0.9 or more is reported beside it.
- Answer keys (`scripts/dynabs_exp1_key.py`, never used in a decision): true parents by
  changing one variable at a time over every state, and true violating groups over every
  in-scope step. If a key does not fit in memory the results of that setting are marked
  "no answer key".

Conditions:

| condition | start | ties | removal |
|---|---|---|---|
| 1a | the file's DBN | wait | off |
| 1b | LLM, 3 different DBNs (temperature 0.7, at most 6 calls) | wait | off |
| 1c | as 1b | LLM picks | off |
| 1d | as 1b | wait | on |
| 1e | the file's DBN with one edge the answer key marks as needed taken away, each such edge in turn; Taxi with 1 passenger, seeds 3000 to 3004 | wait | off |

Reference rows, no loop: the hand-written D-FOCI abstraction and the full state (Taxi).

1b, 1c and 1d wait for the endpoint, the model and the prompt text to be agreed.

## 2. Predictions, written before the runs

1. With 1 passenger there are no unfixable and no open groups.
2. With 2 and 3 passengers the groups where another passenger matters are unfixable in
   scope, they equal the answer key's violating groups, and no edge is added for them.
3. 1c resolves ties in fewer rounds than 1b, with no more wrong edges.
4. 1d: harmful removals (removed edges the answer key marks as needed) = 0.
5. 1e: a proven pair restores the removed edge in every run, and no other edge is added.

Not predictions, noted before the runs from two trial runs on the toy domains (seed 3000,
outside the result folder): proven pairs do occur there, and Grabber's `get` showed groups
unfixable in scope (another item decides what a grab does). No prediction was made for the
toy domains.
