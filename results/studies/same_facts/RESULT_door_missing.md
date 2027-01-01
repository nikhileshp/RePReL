> **OLD, do not use these numbers.** Why, and what replaces them: `results/STATUS.md`.

# Both distances: results with the corrected prompt (December 29)

**The Dungeon World column here is invalid (the door was missing from the neighbor facts); see RESULT.md.**

LLM: 420 new calls, 0 of 1,679 candidates crashed (first prompt: 334 of 1,680, RESULT_first_prompt.md). D2L and GRL are the runs of December 28. Values are success on the whole task on larger maps, through / around obstacles; LLM: 5 runs, D2L and GRL: 5 seeds. The last column is around minus through over the domains with two versions, with a 95% interval. For D2L and GRL it covers seeds only, not feature selections or maps. D2L's exact selection (maxsat) stopped at its 10-minute limit in 19 of 28 cases.

llm: the rule so far. llm-repeats: smallest share of new abstract states. llm-fewest: fewest abstract states. greedy, maxsat: D2L's two selections.

```

zero: through / around
llm          0.983/0.994  0.034/0.012  0.830/0.953  0.565/0.033  0.427/0.967  1.000/-      0.999/-      +0.024 [-0.042, +0.090] over 5
llm-repeats  0.982/0.994  0.034/0.012  0.900/0.953  0.565/0.033  -/-          1.000/-      -/-          -0.123 [-0.200, -0.049] over 4
llm-fewest   0.789/0.982  0.001/0.001  0.900/1.000  0.949/0.072  0.772/1.000  1.000/-      0.808/-      -0.071 [-0.148, +0.022] over 5
greedy       0.000/0.000  0.000/0.000  0.498/1.000  0.000/0.000  0.723/1.000  0.220/-      1.000/-      +0.156 [+0.154, +0.158] over 5
maxsat       0.000/0.000  0.000/0.000  0.000/0.063  0.000/0.000  0.000/1.000  0.000/-      1.000/-      +0.213 [+0.212, +0.213] over 5
grl          0.014/0.130  0.000/0.000  0.021/0.009  0.002/0.003  0.003/0.007  0.000/-      0.001/-      +0.022 [+0.002, +0.043] over 5

warm: through / around
llm          0.873/0.828  0.011/0.015  0.621/0.907  0.612/0.350  0.755/0.877  0.855/-      0.709/-      +0.021 [-0.041, +0.085] over 5
llm-repeats  0.872/0.909  0.011/0.015  0.665/0.915  0.612/0.350  -/-          0.855/-      -/-          +0.007 [-0.064, +0.083] over 4
llm-fewest   0.906/0.849  0.008/0.008  0.507/0.823  0.561/0.165  0.765/0.757  0.916/-      0.478/-      -0.029 [-0.094, +0.036] over 5
greedy       0.177/0.483  0.000/0.000  0.289/0.951  0.056/0.000  0.029/0.126  0.410/-      0.609/-      +0.202 [+0.165, +0.239] over 5
maxsat       0.003/0.003  0.000/0.000  0.231/0.292  0.000/0.000  0.198/0.887  0.000/-      0.609/-      +0.150 [+0.125, +0.173] over 5
grl          0.187/0.400  0.000/0.020  0.651/0.502  0.010/0.000  0.314/0.353  0.007/-      0.022/-      +0.023 [-0.062, +0.101] over 5
```
