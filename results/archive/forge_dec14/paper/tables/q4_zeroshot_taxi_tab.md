| abstraction (tabular, trained on 3 passengers) | seeds | final on 3 | zero-shot on 4 |
|---|---|---|---|
| FORGE: invented wrong_pickup_here (Haiku r5) | 5 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| Grammar replace (∃ waiting passenger bit) | 5 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| Expert-written | 5 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| Refine+Drop (at(P), at(taxi)) | 5 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| Refine only (model-irrelevant) | 5 | 0.03 ± 0.03 | 0.31 ± 0.06 |
| Grounded | 5 | 1.00 ± 0.00 | 0.27 ± 0.08 |
| No abstraction | 5 | 0.00 ± 0.00 | 0.00 ± 0.01 |
