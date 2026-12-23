# Exact Q* audit on sampled states, craftworld go_to

3000 sampled in-scope states with exact Q* (0 unresolved), seed 0, gamma 0.99.

| abstraction | abstract states (in sample) | states losing the optimal action | max value lost | states whose group differs in Q* | epsilon | mean Q* deviation |
|---|---|---|---|---|---|---|
| Expert-written | 2973 | 0 (0.0%) | 0.000 | 0.2% | 21.584 | 0.0143 |
| Refine only | 2986 | 0 (0.0%) | 0.000 | 0.0% | 0.000 | 0.0000 |
| Refine+Drop | 2972 | 2 (0.1%) | 0.201 | 0.1% | 0.608 | 0.0002 |
