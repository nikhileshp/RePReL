# D2L description-logic features, k=5, operator pickup (4x4 RDDL Taxi)

D2L (the feature generator GRL uses; Karia & Srivastava IJCAI-22) at max concept size 5. The features are scored as a state abstraction against exact Q* on four_walls_2p (open 4x4 + 3 wall layouts, 2 passengers), using taxi_propose.score unchanged.

## How it was produced
1. PDDL plus D2L samples of **every** exact state. There is one instance per (layout, P), with goal (in P t) for pickup and (delivered P) for drop. Each sample is the operator's states plus the goal states one step away, with the model's legal transitions:
   `uv run python -m reprel.rddl.taxi_d2l export --op pickup` (written to /home/nick/Projects/third_party/taxi_ghn/rddl4x4_k9/pickup; the k=5 dir rddl4x4_k5 holds copies of the same files).
2. D2L C++ featuregen, with settings as in GHN/scripts/d2l_features.py (concept-generation timeout 3600 s, not reached):
   `GHN/grl_env/bin/python run_d2l.py --dir pickup --max-concept-size 5` (in taxi_ghn/rddl4x4_k5).
   features_all.txt = features.io, GRL's list (D2L features without Star).
3. Values from GHN's runtime DL evaluator, and GRL's action-parameter memberships:
   `GHN/grl_env/bin/python membership.py --dir pickup`.
   Checks: for k=9, the evaluator matches the C++ matrix on every state and feature. Three features recomputed by hand from the reprel state view (grid distance to the nearest dest, objects on dest(P), empty cells) match on every state (hand_check.py).
   For the test sets, the **training** features.io is evaluated on the test states (`membership.py --dir test_<set>/pickup --features pickup/features.io`). These are the same features, not a new pool.
4. `uv run python -m reprel.rddl.taxi_d2l score --op pickup [--dir .../rddl4x4_k5 --out results/rddl_taxi/d2l_k5]` writes scores.json and features_greedy_<psi>.txt.
5. `... taxi_d2l generalize --op pickup --set four_open_3p,five_2p,walls_new_2p` writes generalize.json, via taxi_generalize.policy/transfer.
6. `... taxi_d2l fewshot --op pickup` writes fewshot_steps.json, via taxi_fewshot TestMDP/train_values/run with the current CHECKPOINTS (steps) and success recorded. fewshot.json (episodes) and fewshot_steps_irregular.json are earlier runs and are kept.

## Representation
- phi(s) = tuple of the D2L feature values of s in its instance. An infinite distance becomes 0, as in GRL's encoder.
- psi has three options:
  - "dir": action name + move offset (MOVE_DIR in taxi_baselines, the psi of the other rows).
  - "grl": GRL's action input, i.e. the name plus each PDDL parameter's membership in each feature's concept (DescriptionLogicMLP._encode_action_params).
  - "cell": the ground RDDL action (absolute target cell).
- greedy: a forward greedy search over features. Each step adds the feature that leaves the fewest ground states in unsafe abstract states, and the search stops when no feature helps. **No subset, including all features, reaches 0 unsafe**, so greedy is not a safe subset.
- The fast scorer used by the search is checked against taxi_propose.score on the all-features and the greedy candidates.
