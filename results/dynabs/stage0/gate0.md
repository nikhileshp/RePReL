# Gate 0: the new evaluate and update against the earlier loop on node variables

Git hash `5af72ef`; `uv run python scripts/dynabs_gate0.py `.

Gate runs compared: 20 of 20 (skipped 0). Same additions in the same order at the same steps: 20; different: 0.

## Where each gate log comes from

| log | used from | also in | .npz matches stored checksum | .pkl matches stored checksum | two copies: .npz / .pkl bytes / content |
|---|---|---|---|---|---|
| b_2_true_1000 | results/dynabs/stage0_p2 | [] | True | False | one copy |
| b_2_true_1001 | results/dynabs/stage0_p2 | [] | True | False | one copy |
| b_2_true_1002 | results/dynabs/stage0_p2 | [] | True | False | one copy |
| b_2_true_1003 | results/dynabs/stage0_p2 | [] | True | False | one copy |
| b_2_true_1004 | results/dynabs/stage0_p2 | [] | True | False | one copy |
| b_2_true_1005 | results/dynabs/stage0_p2 | [] | True | False | one copy |
| b_2_true_1006 | results/dynabs/stage0_p2 | [] | True | False | one copy |
| b_2_true_1007 | results/dynabs/stage0_p2 | [] | True | False | one copy |
| b_2_true_1008 | results/dynabs/stage0_p2 | [] | True | False | one copy |
| b_2_true_1009 | results/dynabs/stage0_p2 | [] | True | False | one copy |
| b_3_true_1000 | results/dynabs/stage0 | [] | True | False | one copy |
| b_3_true_1001 | results/dynabs/stage0 | [] | True | False | one copy |
| b_3_true_1002 | results/dynabs/stage0 | [] | True | False | one copy |
| b_3_true_1003 | results/dynabs/stage0 | [] | True | False | one copy |
| b_3_true_1004 | results/dynabs/stage0 | [] | True | False | one copy |
| b_3_true_1005 | results/dynabs/stage0 | [] | True | False | one copy |
| b_3_true_1006 | results/dynabs/stage0 | [] | True | False | one copy |
| b_3_true_1007 | results/dynabs/stage0 | [] | True | False | one copy |
| b_3_true_1008 | results/dynabs/stage0 | [] | True | False | one copy |
| b_3_true_1009 | results/dynabs/stage0_p3_1009 | [] | True | False | one copy |

## The gate: reference (earlier loop, node variables only) and new code

| log | reference additions (variable, step, how) | new additions (variable, step) | first difference | reference: waits | reference: conflicts left (all / support two) | new: conflicts left with support two, by status | new: by target | new: open ties |
|---|---|---|---|---|---|---|---|---|
| b_2_true_1000 | [('dest(P,Location)', 24000, 'direct')] | [('dest(P,Location)', 24000)] | none | {'wrong, not explained by any listed variable': 110} | 22 / 5 | {'unexplained': 10} | {'reward': 5, 'terminated': 5} | [] |
| b_2_true_1001 | [('dest(P,Location)', 22000, 'direct')] | [('dest(P,Location)', 22000)] | none | {'wrong, not explained by any listed variable': 102} | 20 / 10 | {'unexplained': 20} | {'reward': 10, 'terminated': 10} | [] |
| b_2_true_1002 | [('dest(P,Location)', 10000, 'direct')] | [('dest(P,Location)', 10000)] | none | {'a direct blame was seen once; waiting for support two': 2, 'wrong, not explained by any listed variable': 101} | 19 / 6 | {'unexplained': 12} | {'reward': 6, 'terminated': 6} | [] |
| b_2_true_1003 | [('dest(P,Location)', 13000, 'direct')] | [('dest(P,Location)', 13000)] | none | {'a direct blame was seen once; waiting for support two': 1, 'wrong, not explained by any listed variable': 86} | 18 / 6 | {'unexplained': 12} | {'reward': 6, 'terminated': 6} | [] |
| b_2_true_1004 | [('dest(P,Location)', 25000, 'direct')] | [('dest(P,Location)', 25000)] | none | {'wrong, not explained by any listed variable': 86} | 18 / 4 | {'unexplained': 8} | {'reward': 4, 'terminated': 4} | [] |
| b_2_true_1005 | [('dest(P,Location)', 14000, 'direct')] | [('dest(P,Location)', 14000)] | none | {'wrong, not explained by any listed variable': 81} | 16 / 5 | {'unexplained': 10} | {'reward': 5, 'terminated': 5} | [] |
| b_2_true_1006 | [('dest(P,Location)', 16000, 'direct')] | [('dest(P,Location)', 16000)] | none | {'wrong, not explained by any listed variable': 99} | 14 / 7 | {'unexplained': 14} | {'reward': 7, 'terminated': 7} | [] |
| b_2_true_1007 | [('dest(P,Location)', 24000, 'direct')] | [('dest(P,Location)', 24000)] | none | {'wrong, not explained by any listed variable': 90} | 17 / 4 | {'unexplained': 8} | {'reward': 4, 'terminated': 4} | [] |
| b_2_true_1008 | [] | [] | none | {'wrong, not explained by any listed variable': 100} | 8 / 4 | {'unexplained': 8} | {'reward': 4, 'terminated': 4} | [] |
| b_2_true_1009 | [('dest(P,Location)', 14000, 'direct')] | [('dest(P,Location)', 14000)] | none | {'wrong, not explained by any listed variable': 108} | 20 / 8 | {'unexplained': 16} | {'reward': 8, 'terminated': 8} | [] |
| b_3_true_1000 | [('dest(P,Location)', 20000, 'direct')] | [('dest(P,Location)', 20000)] | none | {'wrong, not explained by any listed variable': 224} | 36 / 35 | {'unexplained': 70} | {'reward': 35, 'terminated': 35} | [] |
| b_3_true_1001 | [('dest(P,Location)', 27000, 'direct')] | [('dest(P,Location)', 27000)] | none | {'a direct blame was seen once; waiting for support two': 3, 'wrong, not explained by any listed variable': 220} | 35 / 35 | {'unexplained': 70} | {'reward': 35, 'terminated': 35} | [] |
| b_3_true_1002 | [('dest(P,Location)', 17000, 'direct')] | [('dest(P,Location)', 17000)] | none | {'wrong, not explained by any listed variable': 207} | 35 / 31 | {'unexplained': 62} | {'reward': 31, 'terminated': 31} | [] |
| b_3_true_1003 | [('dest(P,Location)', 17000, 'direct')] | [('dest(P,Location)', 17000)] | none | {'wrong, not explained by any listed variable': 219} | 34 / 31 | {'unexplained': 62} | {'reward': 31, 'terminated': 31} | [] |
| b_3_true_1004 | [('dest(P,Location)', 29000, 'direct')] | [('dest(P,Location)', 29000)] | none | {'wrong, not explained by any listed variable': 231} | 35 / 31 | {'unexplained': 62} | {'reward': 31, 'terminated': 31} | [] |
| b_3_true_1005 | [('dest(P,Location)', 26000, 'direct')] | [('dest(P,Location)', 26000)] | none | {'wrong, not explained by any listed variable': 200} | 35 / 32 | {'unexplained': 64} | {'reward': 32, 'terminated': 32} | [] |
| b_3_true_1006 | [('dest(P,Location)', 16000, 'direct')] | [('dest(P,Location)', 16000)] | none | {'wrong, not explained by any listed variable': 218} | 36 / 33 | {'unexplained': 66} | {'reward': 33, 'terminated': 33} | [] |
| b_3_true_1007 | [('dest(P,Location)', 27000, 'direct')] | [('dest(P,Location)', 27000)] | none | {'wrong, not explained by any listed variable': 211, 'a direct blame was seen once; waiting for support two': 7} | 36 / 34 | {'unexplained': 68} | {'reward': 34, 'terminated': 34} | [] |
| b_3_true_1008 | [('dest(P,Location)', 19000, 'direct')] | [('dest(P,Location)', 19000)] | none | {'a direct blame was seen once; waiting for support two': 3, 'wrong, not explained by any listed variable': 223} | 35 / 33 | {'unexplained': 66} | {'reward': 33, 'terminated': 33} | [] |
| b_3_true_1009 | [('dest(P,Location)', 15000, 'direct')] | [('dest(P,Location)', 15000)] | none | {'wrong, not explained by any listed variable': 195} | 35 / 34 | {'unexplained': 68} | {'reward': 34, 'terminated': 34} | [] |

## Check of the re-collected rows: the stored loops of the earlier experiment

Stored loops replayed (they could add the summary variables): 75; same additions: 72; different: 3.

| log | start | stored (variable, step, how) | new (variable, step) | first difference |
|---|---|---|---|---|
| b_2_true_1001 | positive | [('at(P,Location)', 9000, 'direct'), ('others:on_agent_cell', 22000, 'direct')] | [('at(P,Location)', 7000), ('others:on_agent_cell', 22000)] | addition 0: stored ('at(P,Location)', 9000), new ('at(P,Location)', 7000) |
| b_3_true_1009 | H | [('others:on_agent_cell', 23000, 'tested')] | [('others:on_agent_cell', 33000)] | addition 0: stored ('others:on_agent_cell', 23000), new ('others:on_agent_cell', 33000) |
| b_3_true_1009 | positive | [('at(P,Location)', 17000, 'direct'), ('others:on_agent_cell', 23000, 'tested')] | [('at(P,Location)', 17000), ('others:on_agent_cell', 33000)] | addition 1: stored ('others:on_agent_cell', 23000), new ('others:on_agent_cell', 33000) |
