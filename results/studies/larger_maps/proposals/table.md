## Pick: the rule so far

| measure | group | exact sizes | larger maps | runs |
|---|---|---|---|---|
| zero-shot success | craftworld | 0.277 | 0.247 | 5 / 5 |
| zero-shot success | goldminer | 0 | 0.565 | 5 / 5 |
| few-shot success | craftworld | 0.696 | 0.594 | 5 / 5 |
| few-shot success | goldminer | 0.138 | 0.703 | 5 / 5 |
| unseen on test maps | craftworld/pick | 0.226 | 0.224 | 5 / 5 |
| unseen on test maps | craftworld/go_to | 0.184 | 0.166 | 5 / 5 |
| unseen on test maps | goldminer/get | 0.304 | 0.0562 | 5 / 5 |
| unseen on test maps | goldminer/reach | 0.124 | 0.0299 | 5 / 5 |
| unseen on test maps | goldminer/mine | 0.682 | 0.0653 | 5 / 5 |
| new on largest training maps | craftworld/pick | 0.245 | 0.215 | 5 / 5 |
| new on largest training maps | craftworld/go_to | 0.283 | 0.251 | 5 / 5 |
| new on largest training maps | goldminer/get | 0.119 | 0.0287 | 5 / 5 |
| new on largest training maps | goldminer/reach | 0.0232 | 0.0377 | 5 / 5 |
| new on largest training maps | goldminer/mine | 0.459 | 0.0411 | 5 / 5 |
| safe | craftworld/pick | 0 | 0 | 5 / 5 |
| safe | craftworld/go_to | 0.6 | 0.4 | 5 / 5 |
| safe | goldminer/get | 0 | 0 | 5 / 5 |
| safe | goldminer/reach | 0 | 0 | 5 / 5 |
| safe | goldminer/mine | 0 | 0 | 5 / 5 |
| without a shared optimal action | craftworld/pick | 0.00573 | 0.0213 | 5 / 5 |
| without a shared optimal action | craftworld/go_to | 0.000282 | 0.00289 | 5 / 5 |
| without a shared optimal action | goldminer/get | 0.00637 | 0.023 | 5 / 5 |
| without a shared optimal action | goldminer/reach | 0.0412 | 0.0773 | 5 / 5 |
| without a shared optimal action | goldminer/mine | 0.0686 | 0.205 | 5 / 5 |
| abstract states | craftworld/pick | 200 | 175 | 5 / 5 |
| abstract states | craftworld/go_to | 147 | 124 | 5 / 5 |
| abstract states | goldminer/get | 257 | 77.8 | 5 / 5 |
| abstract states | goldminer/reach | 24.4 | 13.6 | 5 / 5 |
| abstract states | goldminer/mine | 3.72e+03 | 157 | 5 / 5 |

- zero-shot success: larger - exact = +0.268, 97.5% interval [+0.012, +0.507]
- few-shot success: larger - exact = +0.231, 97.5% interval [+0.015, +0.427]
- unseen on test maps: larger - exact = -0.196, 97.5% interval [-0.290, -0.101]
- new on largest training maps: larger - exact = -0.111, 97.5% interval [-0.184, -0.036]
- safe: larger - exact = -0.040, 97.5% interval [-0.160, +0.120]
- without a shared optimal action: larger - exact = +0.042, 97.5% interval [+0.022, +0.062]
- abstract states: larger - exact = -760.240, 97.5% interval [-1189.803, -356.238]

## Pick: smallest share of new abstract states

| measure | group | exact sizes | larger maps | runs |
|---|---|---|---|---|
| zero-shot success | craftworld | 0.765 | 0.763 | 5 / 5 |
| zero-shot success | goldminer | 0.58 | 0.786 | 5 / 5 |
| few-shot success | craftworld | 0.597 | 0.706 | 5 / 5 |
| few-shot success | goldminer | 0.574 | 0.657 | 5 / 5 |
| unseen on test maps | craftworld/pick | 0 | 0.000535 | 5 / 5 |
| unseen on test maps | craftworld/go_to | 0.0125 | 0 | 5 / 5 |
| unseen on test maps | goldminer/get | 0.0113 | 0.00675 | 5 / 5 |
| unseen on test maps | goldminer/reach | 0.12 | 0.024 | 5 / 5 |
| unseen on test maps | goldminer/mine | 0 | 0 | 5 / 5 |
| new on largest training maps | craftworld/pick | 0.000759 | 0 | 5 / 5 |
| new on largest training maps | craftworld/go_to | 0.0256 | 0.0281 | 5 / 5 |
| new on largest training maps | goldminer/get | 0.00117 | 0 | 5 / 5 |
| new on largest training maps | goldminer/reach | 0 | 0 | 5 / 5 |
| new on largest training maps | goldminer/mine | 0.00948 | 0 | 5 / 5 |
| safe | craftworld/pick | 0 | 0 | 5 / 5 |
| safe | craftworld/go_to | 0 | 0 | 5 / 5 |
| safe | goldminer/get | 0 | 0 | 5 / 5 |
| safe | goldminer/reach | 0 | 0 | 5 / 5 |
| safe | goldminer/mine | 0 | 0 | 5 / 5 |
| without a shared optimal action | craftworld/pick | 0.116 | 0.112 | 5 / 5 |
| without a shared optimal action | craftworld/go_to | 0.0533 | 0.0629 | 5 / 5 |
| without a shared optimal action | goldminer/get | 0.0669 | 0.0501 | 5 / 5 |
| without a shared optimal action | goldminer/reach | 0.0782 | 0.0908 | 5 / 5 |
| without a shared optimal action | goldminer/mine | 0.295 | 0.284 | 5 / 5 |
| abstract states | craftworld/pick | 26.2 | 23.6 | 5 / 5 |
| abstract states | craftworld/go_to | 25.2 | 15.4 | 5 / 5 |
| abstract states | goldminer/get | 37.2 | 31.8 | 5 / 5 |
| abstract states | goldminer/reach | 12.6 | 9.6 | 5 / 5 |
| abstract states | goldminer/mine | 89.6 | 49.6 | 5 / 5 |

- zero-shot success: larger - exact = +0.102, 97.5% interval [-0.206, +0.391]
- few-shot success: larger - exact = +0.096, 97.5% interval [-0.117, +0.304]
- unseen on test maps: larger - exact = -0.023, 97.5% interval [-0.066, +0.008]
- new on largest training maps: larger - exact = -0.002, 97.5% interval [-0.005, +0.002]
- safe: larger - exact = +0.000, 97.5% interval [+0.000, +0.000]
- without a shared optimal action: larger - exact = -0.002, 97.5% interval [-0.029, +0.026]
- abstract states: larger - exact = -12.160, 97.5% interval [-23.600, -0.840]

## Pick: fewest abstract states

| measure | group | exact sizes | larger maps | runs |
|---|---|---|---|---|
| zero-shot success | craftworld | 0.753 | 0.701 | 5 / 5 |
| zero-shot success | goldminer | 0.733 | 0.653 | 5 / 5 |
| few-shot success | craftworld | 0.632 | 0.609 | 5 / 5 |
| few-shot success | goldminer | 0.398 | 0.597 | 5 / 5 |
| unseen on test maps | craftworld/pick | 0.000535 | 0 | 5 / 5 |
| unseen on test maps | craftworld/go_to | 0.0125 | 0 | 5 / 5 |
| unseen on test maps | goldminer/get | 0 | 0 | 5 / 5 |
| unseen on test maps | goldminer/reach | 0.00034 | 0.048 | 5 / 5 |
| unseen on test maps | goldminer/mine | 0 | 0 | 5 / 5 |
| new on largest training maps | craftworld/pick | 0.00809 | 0 | 5 / 5 |
| new on largest training maps | craftworld/go_to | 0.0256 | 0.0281 | 5 / 5 |
| new on largest training maps | goldminer/get | 0.0019 | 0 | 5 / 5 |
| new on largest training maps | goldminer/reach | 0 | 0 | 5 / 5 |
| new on largest training maps | goldminer/mine | 0.00948 | 0.00316 | 5 / 5 |
| safe | craftworld/pick | 0 | 0 | 5 / 5 |
| safe | craftworld/go_to | 0 | 0 | 5 / 5 |
| safe | goldminer/get | 0 | 0 | 5 / 5 |
| safe | goldminer/reach | 0 | 0 | 5 / 5 |
| safe | goldminer/mine | 0 | 0 | 5 / 5 |
| without a shared optimal action | craftworld/pick | 0.182 | 0.163 | 5 / 5 |
| without a shared optimal action | craftworld/go_to | 0.0829 | 0.0629 | 5 / 5 |
| without a shared optimal action | goldminer/get | 0.13 | 0.132 | 5 / 5 |
| without a shared optimal action | goldminer/reach | 0.251 | 0.238 | 5 / 5 |
| without a shared optimal action | goldminer/mine | 0.327 | 0.334 | 5 / 5 |
| abstract states | craftworld/pick | 24.6 | 21.2 | 5 / 5 |
| abstract states | craftworld/go_to | 20.2 | 15.4 | 5 / 5 |
| abstract states | goldminer/get | 13.8 | 11.6 | 5 / 5 |
| abstract states | goldminer/reach | 5.6 | 3.8 | 5 / 5 |
| abstract states | goldminer/mine | 62.8 | 23.8 | 5 / 5 |

- zero-shot success: larger - exact = -0.066, 97.5% interval [-0.337, +0.192]
- few-shot success: larger - exact = +0.088, 97.5% interval [-0.184, +0.339]
- unseen on test maps: larger - exact = +0.007, 97.5% interval [-0.008, +0.029]
- new on largest training maps: larger - exact = -0.003, 97.5% interval [-0.008, +0.002]
- safe: larger - exact = +0.000, 97.5% interval [+0.000, +0.000]
- without a shared optimal action: larger - exact = -0.009, 97.5% interval [-0.064, +0.043]
- abstract states: larger - exact = -10.240, 97.5% interval [-18.800, -2.559]
