# Q*_o learned from sampled transitions (no settable simulator)

Code: `reprel/rddl/sampled_q.py` (collector), `sampled_select.py` (Taxi), `bw_sampled_select.py` (Box World).

**Protocol.** Each episode starts from a normal reset (a start state drawn uniformly). The planner picks the next operator
grounding (Taxi: RePReL m_achieve; Box World: the box-chain plan). The agent acts from the current state only and logs
(s, a, r, s', terminal) with the HTN wrapper reward (+11 on beta_o, -11 when the precondition breaks, env reward otherwise).
Exploration: epsilon-greedy, eps = 0.1, untried actions start at q0 = 11 (optimistic), ties broken at random.
One Q-table per grounding, alpha = 1 (the domains are deterministic). After collection, Q is re-fitted by replaying the
logged transitions to convergence (experience replay; a successor's value is the max over the actions tried there).
Nothing is ever set to a stored state. The exact model is used only to answer step(a) from the current state and to compare.

**D_o used for selection.** States where every applicable action was tried, and no state within 3 steps along tried
actions has an applicable action that was never tried (otherwise its value may rest on an untried action).

| | Taxi (4 training maps, 2 passengers) | Box World (4 training maps) |
|---|---|---|
| Steps | 5M per seed, 3 seeds | 1M per seed, 3 seeds |
| (s,a) pairs reachable from resets under the planner | 72% of the exact operator states x actions (pickup(p2) only after p1 is delivered) | all non-duplicate states |
| Learned optimal set = exact, on states with every action tried | 99.97-99.98% (online Q-learning alone: 86%) | 100% (online alone: 96%) |
| States kept for selection | ~96% of pickup states, ~100% of drop | all |
| Candidates with a different safe verdict | 0 of 40 | 0 of 80 (states and unsafe counts identical) |
| Picks (deviation <= .05 / smallest safe) | pickup 119 / 119, drop 144 / 117: unchanged | pick_key r10c3 (286), unlock 153 / 97: unchanged |

Without the 3-step rule, Taxi pickup at 5M had 1-3 candidates that gained 1 unsafe state in 2 of 3 seeds
(e.g. 119 -> 1 unsafe), which moved the pick. Ours (held-out pick) was not re-checked here.
