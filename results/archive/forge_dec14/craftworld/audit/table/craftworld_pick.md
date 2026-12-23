# Exact Q* audit on sampled states, craftworld pick

1822 sampled in-scope states with exact Q* (0 unresolved), seed 0, gamma 0.99.

| abstraction | abstract states (in sample) | states losing the optimal action | max value lost | states whose group differs in Q* | epsilon | mean Q* deviation |
|---|---|---|---|---|---|---|
| Expert-written | 1454 | 0 (0.0%) | 0.000 | 7.8% | 0.205 | 0.0074 |
| Refine only | 1809 | 0 (0.0%) | 0.000 | 0.0% | 0.000 | 0.0000 |
| Refine+Drop | 1603 | 7 (0.4%) | 0.205 | 7.9% | 0.824 | 0.0092 |
