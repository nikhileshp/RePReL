# Prompt text of Experiment 1, Fickle Taxi (draft, 2026-12-10)

The Taxi prompts of `../exp1/` rewritten for the Fickle Taxi (Dietterich 2000, Section 7.1;
`TaxiConfig(slip_prob=0.2, fickle_prob=0.3)`), for new LLM starting DBNs
(`scripts/dynabs_exp1_generate.py --prompt-dir reprel/llm_start/generate/prompts/exp1_fickle`).

Differences from `../exp1/taxi_*`:

- `taxi_rules.txt`: the destination no longer "never changes during an episode"; a new
  paragraph says when and how it can change once; the moves slip (0.8 / 0.1 / 0.1). The
  title is "Fickle Taxi". Pickup, dropoff and the rewards are unchanged.
- `taxi_predicates.txt`: `dest(X, Location)` notes that it can change once; new
  `dest-fixed(X)`.
- `taxi_pickup.txt`, `taxi_drop.txt`: the operator text of `../exp1/` unchanged, followed by
  three added lines: when the Next node `terminated` is true, which Now nodes the parents of
  `reward` and `terminated` must be, and why the operator's own effect is not a useful parent
  of them.

Only the Taxi files are here: the folder serves the Fickle Taxi alone.
