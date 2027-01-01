> **OLD, do not use these numbers.** Why, and what replaces them: `results/STATUS.md`.

# Both distances: results (December 30, Dungeon World repeated)

Values are success on the whole task on larger maps, through / around obstacles; LLM: 5 runs, D2L and GRL: 5 seeds. The last column is around minus through over the domains with two versions, with a 95% interval. For D2L and GRL it covers seeds only, not feature selections or maps.

Dungeon World: until December 30 the door's cell was missing from the neighbor facts, so every distance to the door was infinite, for all methods (old numbers: RESULT_door_missing.md). Its LLM runs (60 calls, 4 of 240 candidates crashed, none safe on the training states) and D2L were repeated with the door. GRL has not been repeated there, so its row is empty. The other domains are the runs of December 28 and 29. D2L's exact selection (maxsat) stopped at its 10-minute limit in most cases, in Dungeon World in all four.

llm: the rule so far. llm-repeats: smallest share of new abstract states. llm-fewest: fewest abstract states. greedy, maxsat: D2L's two selections. "warm" is the few-shot success at the end of learning.

Made by `python results/studies/same_facts/compare.py score_final` (score_final = score_proposals_v2 with Dungeon World from score_proposals_v3).

```
method       MiniGrid     Dungeon      CraftWorld   Gold Miner   Box World    Office       Taxi         around minus through

zero: through / around
llm          0.983/0.994  0.820/0.933  0.830/0.953  0.565/0.033  0.427/0.967  1.000/-      0.999/-      +0.051 [-0.031, +0.139] over 5
llm-repeats  0.982/0.994  0.820/0.933  0.900/0.953  0.565/0.033  -/-          1.000/-      -/-          -0.089 [-0.185, +0.016] over 4
llm-fewest   0.789/0.982  0.329/0.365  0.900/1.000  0.949/0.072  0.772/1.000  1.000/-      0.808/-      -0.064 [-0.180, +0.060] over 5
greedy       0.000/0.000  0.000/0.000  0.498/1.000  0.000/0.000  0.723/1.000  0.220/-      1.000/-      +0.156 [+0.154, +0.158] over 5
maxsat       0.000/0.000  0.000/0.000  0.000/0.063  0.000/0.000  0.000/1.000  0.000/-      1.000/-      +0.213 [+0.212, +0.213] over 5
grl          0.014/0.130  -/-          0.021/0.009  0.002/0.003  0.003/0.007  0.000/-      0.001/-      +0.027 [+0.003, +0.053] over 4

warm: through / around
llm          0.873/0.828  0.906/0.952  0.621/0.907  0.612/0.350  0.755/0.877  0.855/-      0.709/-      +0.030 [-0.037, +0.097] over 5
llm-repeats  0.872/0.909  0.906/0.952  0.665/0.915  0.612/0.350  -/-          0.855/-      -/-          +0.017 [-0.056, +0.094] over 4
llm-fewest   0.906/0.849  0.827/0.872  0.507/0.823  0.561/0.165  0.765/0.757  0.916/-      0.478/-      -0.020 [-0.093, +0.053] over 5
greedy       0.177/0.483  0.000/0.000  0.289/0.951  0.056/0.000  0.029/0.126  0.410/-      0.609/-      +0.202 [+0.165, +0.240] over 5
maxsat       0.003/0.003  0.000/0.000  0.231/0.292  0.000/0.000  0.198/0.887  0.000/-      0.609/-      +0.150 [+0.124, +0.173] over 5
grl          0.187/0.400  -/-          0.651/0.502  0.010/0.000  0.314/0.353  0.007/-      0.022/-      +0.023 [-0.080, +0.118] over 4
```
