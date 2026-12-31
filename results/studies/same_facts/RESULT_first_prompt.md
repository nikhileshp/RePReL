> **OLD, do not use these numbers.** Why, and what replaces them: `results/STATUS.md`.

# Both distances: results with the first prompt (December 28)

The LLM rows are provisional: 334 of 1,680 candidates crashed on an unclear prompt (PLAN.md). Values are success on the whole task on larger maps, through / around obstacles. The last column is around minus through over the five domains with two versions, with a 95% interval. For D2L and GRL it covers seeds only, not feature selections or maps. D2L's exact selection (maxsat) stopped at its 10-minute limit in 19 of 28 cases.

```

zero: through / around
llm          0.682/0.714  0.044/0.190  0.900/1.000  0.584/0.000  0.428/0.933  1.000/-      0.800/-      +0.040 [-0.085, +0.168] over 5
llm-repeats  0.654/0.714  0.044/0.190  0.900/1.000  0.584/0.000  -/-          1.000/-      -/-          -0.069 [-0.229, +0.095] over 4
llm-fewest   0.199/0.124  0.004/0.004  0.900/1.000  0.832/0.000  0.465/1.000  1.000/-      0.800/-      -0.055 [-0.172, +0.058] over 5
greedy       0.000/0.000  0.000/0.000  0.498/1.000  0.000/0.000  0.723/1.000  0.220/-      1.000/-      +0.156 [+0.154, +0.158] over 5
maxsat       0.000/0.000  0.000/0.000  0.000/0.063  0.000/0.000  0.000/1.000  0.000/-      1.000/-      +0.213 [+0.212, +0.213] over 5
grl          0.014/0.130  0.000/0.000  0.021/0.009  0.002/0.003  0.003/0.007  0.000/-      0.001/-      +0.022 [+0.002, +0.043] over 5

warm: through / around
llm          0.701/0.555  0.005/0.162  0.661/0.844  0.645/0.274  0.793/0.860  0.855/-      0.542/-      -0.022 [-0.132, +0.099] over 5
llm-repeats  0.713/0.555  0.005/0.162  0.624/0.844  0.645/0.311  -/-          0.855/-      -/-          -0.029 [-0.167, +0.120] over 4
llm-fewest   0.611/0.475  0.004/0.010  0.566/0.819  0.468/0.031  0.630/0.764  0.936/-      0.460/-      -0.036 [-0.147, +0.078] over 5
greedy       0.177/0.483  0.000/0.000  0.289/0.951  0.056/0.000  0.029/0.126  0.410/-      0.609/-      +0.202 [+0.165, +0.239] over 5
maxsat       0.003/0.003  0.000/0.000  0.231/0.292  0.000/0.000  0.198/0.887  0.000/-      0.609/-      +0.150 [+0.125, +0.173] over 5
grl          0.187/0.400  0.000/0.020  0.651/0.502  0.010/0.000  0.314/0.353  0.007/-      0.022/-      +0.023 [-0.062, +0.101] over 5
```
