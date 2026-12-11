# SUPERSEDED by pool_summary.md (fixed pool). Box World: share of rows in conflicting groups, Ours' phi vs D-FOCI (RePReL), per iteration

Rows: each iteration's own rows. Conflict: a (phi(s), action) group whose rows disagree on the reward, the ending or phi(s'). Median [min–max] over seeds. Script: `scripts/dynabs_boxworld_aliasing.py`.

## pick_key

| start | N | stage | seeds | Ours' phi | D-FOCI (RePReL) |
|---|---|---|---|---|---|
| Ours (LLM start) | 10K | iteration 0 | 10 | 0.462 [0.038–0.531] | 0.560 [0.490–0.603] |
| Ours (LLM start) | 10K | iteration 1 | 10 | 0.037 [0.025–0.058] | 0.545 [0.521–0.598] |
| Ours (LLM start) | 10K | iteration 2 | 10 | 0.054 [0.034–0.073] | 0.580 [0.539–0.598] |
| Ours (LLM start) | 10K | iteration 3 | 10 | 0.057 [0.039–0.084] | 0.555 [0.536–0.584] |
| Ours (LLM start) | 10K | iteration 4 | 4 | 0.060 [0.045–0.079] | 0.568 [0.567–0.586] |
| Ours (LLM start) | 10K | iteration 5 | 1 | 0.048 [0.048–0.048] | 0.584 [0.584–0.584] |
| Ours (LLM start) | 10K | final | 10 | 0.354 [0.296–0.375] | 0.557 [0.530–0.612] |
| Ours (LLM start) | 25K | iteration 0 | 10 | 0.671 [0.071–0.715] | 0.599 [0.564–0.649] |
| Ours (LLM start) | 25K | iteration 1 | 10 | 0.109 [0.091–0.131] | 0.627 [0.614–0.653] |
| Ours (LLM start) | 25K | iteration 2 | 10 | 0.112 [0.090–0.124] | 0.638 [0.622–0.648] |
| Ours (LLM start) | 25K | iteration 3 | 10 | 0.107 [0.091–0.129] | 0.632 [0.614–0.661] |
| Ours (LLM start) | 25K | final | 10 | 0.282 [0.221–0.302] | 0.560 [0.544–0.624] |
| Ours (LLM start) | 50K | iteration 0 | 10 | 0.790 [0.122–0.815] | 0.628 [0.600–0.672] |
| Ours (LLM start) | 50K | iteration 1 | 10 | 0.186 [0.157–0.217] | 0.635 [0.619–0.651] |
| Ours (LLM start) | 50K | iteration 2 | 10 | 0.166 [0.149–0.187] | 0.645 [0.622–0.664] |
| Ours (LLM start) | 50K | iteration 3 | 10 | 0.151 [0.141–0.168] | 0.652 [0.632–0.666] |
| Ours (LLM start) | 50K | final | 10 | 0.232 [0.221–0.245] | 0.579 [0.576–0.586] |
| Ours (LLM start) | 100K | iteration 0 | 10 | 0.833 [0.162–0.862] | 0.647 [0.628–0.683] |
| Ours (LLM start) | 100K | iteration 1 | 10 | 0.309 [0.285–0.384] | 0.539 [0.504–0.559] |
| Ours (LLM start) | 100K | iteration 2 | 10 | 0.248 [0.225–0.269] | 0.577 [0.565–0.590] |
| Ours (LLM start) | 100K | iteration 3 | 10 | 0.229 [0.221–0.250] | 0.577 [0.572–0.585] |
| Ours (LLM start) | 100K | final | 10 | 0.230 [0.216–0.239] | 0.576 [0.573–0.581] |
| Ours (PDDL start) | 10K | iteration 0 | 10 | 0.509 [0.399–0.537] | 0.533 [0.501–0.604] |
| Ours (PDDL start) | 10K | iteration 1 | 10 | 0.042 [0.019–0.411] | 0.568 [0.519–0.601] |
| Ours (PDDL start) | 10K | iteration 2 | 10 | 0.056 [0.034–0.087] | 0.582 [0.550–0.619] |
| Ours (PDDL start) | 10K | iteration 3 | 10 | 0.062 [0.039–0.085] | 0.581 [0.547–0.609] |
| Ours (PDDL start) | 10K | iteration 4 | 4 | 0.084 [0.041–0.100] | 0.570 [0.558–0.592] |
| Ours (PDDL start) | 10K | final | 10 | 0.355 [0.335–0.390] | 0.555 [0.522–0.562] |
| Ours (PDDL start) | 25K | iteration 0 | 10 | 0.695 [0.667–0.748] | 0.590 [0.572–0.620] |
| Ours (PDDL start) | 25K | iteration 1 | 10 | 0.100 [0.088–0.128] | 0.633 [0.613–0.656] |
| Ours (PDDL start) | 25K | iteration 2 | 10 | 0.117 [0.097–0.136] | 0.633 [0.620–0.650] |
| Ours (PDDL start) | 25K | iteration 3 | 10 | 0.110 [0.084–0.140] | 0.641 [0.618–0.653] |
| Ours (PDDL start) | 25K | final | 10 | 0.285 [0.275–0.299] | 0.563 [0.534–0.576] |
| Ours (PDDL start) | 50K | iteration 0 | 10 | 0.793 [0.761–0.823] | 0.616 [0.609–0.631] |
| Ours (PDDL start) | 50K | iteration 1 | 10 | 0.186 [0.163–0.204] | 0.636 [0.622–0.648] |
| Ours (PDDL start) | 50K | iteration 2 | 10 | 0.164 [0.152–0.191] | 0.640 [0.631–0.657] |
| Ours (PDDL start) | 50K | iteration 3 | 10 | 0.158 [0.145–0.171] | 0.649 [0.635–0.657] |
| Ours (PDDL start) | 50K | final | 10 | 0.226 [0.214–0.236] | 0.582 [0.574–0.590] |
| Ours (PDDL start) | 100K | iteration 0 | 10 | 0.831 [0.823–0.862] | 0.648 [0.621–0.658] |
| Ours (PDDL start) | 100K | iteration 1 | 10 | 0.304 [0.272–0.316] | 0.547 [0.518–0.562] |
| Ours (PDDL start) | 100K | iteration 2 | 10 | 0.234 [0.219–0.243] | 0.581 [0.574–0.586] |
| Ours (PDDL start) | 100K | iteration 3 | 10 | 0.220 [0.207–0.236] | 0.582 [0.572–0.593] |
| Ours (PDDL start) | 100K | final | 10 | 0.227 [0.220–0.238] | 0.581 [0.573–0.582] |

## unlock

| start | N | stage | seeds | Ours' phi | D-FOCI (RePReL) |
|---|---|---|---|---|---|
| Ours (LLM start) | 10K | iteration 0 | 10 | 0.779 [0.237–0.785] | 0.653 [0.604–0.731] |
| Ours (LLM start) | 10K | iteration 1 | 10 | 0.025 [0.018–0.082] | 0.700 [0.689–0.708] |
| Ours (LLM start) | 10K | iteration 2 | 10 | 0.036 [0.026–0.089] | 0.720 [0.693–0.754] |
| Ours (LLM start) | 10K | iteration 3 | 10 | 0.037 [0.015–0.088] | 0.730 [0.675–0.749] |
| Ours (LLM start) | 10K | iteration 4 | 4 | 0.030 [0.023–0.096] | 0.740 [0.729–0.744] |
| Ours (LLM start) | 10K | iteration 5 | 1 | 0.031 [0.031–0.031] | 0.736 [0.736–0.736] |
| Ours (LLM start) | 10K | final | 10 | 0.211 [0.181–0.334] | 0.758 [0.739–0.804] |
| Ours (LLM start) | 25K | iteration 0 | 10 | 0.776 [0.430–0.783] | 0.691 [0.660–0.718] |
| Ours (LLM start) | 25K | iteration 1 | 10 | 0.075 [0.053–0.140] | 0.757 [0.726–0.780] |
| Ours (LLM start) | 25K | iteration 2 | 10 | 0.076 [0.065–0.157] | 0.761 [0.755–0.780] |
| Ours (LLM start) | 25K | iteration 3 | 10 | 0.068 [0.055–0.160] | 0.775 [0.764–0.788] |
| Ours (LLM start) | 25K | final | 10 | 0.155 [0.138–0.267] | 0.770 [0.764–0.776] |
| Ours (LLM start) | 50K | iteration 0 | 10 | 0.780 [0.514–0.784] | 0.720 [0.701–0.736] |
| Ours (LLM start) | 50K | iteration 1 | 10 | 0.127 [0.108–0.156] | 0.779 [0.774–0.786] |
| Ours (LLM start) | 50K | iteration 2 | 10 | 0.094 [0.082–0.107] | 0.789 [0.781–0.800] |
| Ours (LLM start) | 50K | iteration 3 | 10 | 0.085 [0.069–0.093] | 0.790 [0.785–0.794] |
| Ours (LLM start) | 50K | final | 10 | 0.137 [0.127–0.155] | 0.772 [0.769–0.777] |
| Ours (LLM start) | 100K | iteration 0 | 10 | 0.783 [0.607–0.786] | 0.734 [0.710–0.743] |
| Ours (LLM start) | 100K | iteration 1 | 10 | 0.230 [0.157–0.257] | 0.750 [0.741–0.778] |
| Ours (LLM start) | 100K | iteration 2 | 10 | 0.134 [0.124–0.152] | 0.771 [0.765–0.777] |
| Ours (LLM start) | 100K | iteration 3 | 10 | 0.138 [0.118–0.146] | 0.769 [0.763–0.776] |
| Ours (LLM start) | 100K | final | 10 | 0.134 [0.124–0.150] | 0.766 [0.761–0.778] |
| Ours (PDDL start) | 10K | iteration 0 | 10 | 0.261 [0.163–0.279] | 0.693 [0.644–0.710] |
| Ours (PDDL start) | 10K | iteration 1 | 10 | 0.030 [0.020–0.040] | 0.679 [0.662–0.696] |
| Ours (PDDL start) | 10K | iteration 2 | 10 | 0.037 [0.023–0.061] | 0.711 [0.683–0.746] |
| Ours (PDDL start) | 10K | iteration 3 | 10 | 0.037 [0.025–0.049] | 0.721 [0.701–0.742] |
| Ours (PDDL start) | 10K | iteration 4 | 4 | 0.037 [0.026–0.043] | 0.721 [0.718–0.745] |
| Ours (PDDL start) | 10K | final | 10 | 0.204 [0.167–0.231] | 0.760 [0.755–0.771] |
| Ours (PDDL start) | 25K | iteration 0 | 10 | 0.389 [0.360–0.442] | 0.703 [0.677–0.743] |
| Ours (PDDL start) | 25K | iteration 1 | 10 | 0.063 [0.042–0.082] | 0.746 [0.730–0.771] |
| Ours (PDDL start) | 25K | iteration 2 | 10 | 0.059 [0.050–0.074] | 0.775 [0.755–0.783] |
| Ours (PDDL start) | 25K | iteration 3 | 10 | 0.051 [0.042–0.069] | 0.774 [0.761–0.789] |
| Ours (PDDL start) | 25K | final | 10 | 0.152 [0.141–0.164] | 0.771 [0.766–0.780] |
| Ours (PDDL start) | 50K | iteration 0 | 10 | 0.512 [0.454–0.541] | 0.720 [0.695–0.735] |
| Ours (PDDL start) | 50K | iteration 1 | 10 | 0.117 [0.100–0.140] | 0.778 [0.761–0.790] |
| Ours (PDDL start) | 50K | iteration 2 | 10 | 0.097 [0.076–0.106] | 0.791 [0.779–0.797] |
| Ours (PDDL start) | 50K | iteration 3 | 10 | 0.087 [0.076–0.091] | 0.790 [0.780–0.798] |
| Ours (PDDL start) | 50K | final | 10 | 0.142 [0.112–0.151] | 0.770 [0.766–0.775] |
| Ours (PDDL start) | 100K | iteration 0 | 10 | 0.586 [0.550–0.603] | 0.725 [0.714–0.748] |
| Ours (PDDL start) | 100K | iteration 1 | 10 | 0.229 [0.190–0.234] | 0.740 [0.724–0.764] |
| Ours (PDDL start) | 100K | iteration 2 | 10 | 0.143 [0.131–0.160] | 0.767 [0.764–0.772] |
| Ours (PDDL start) | 100K | iteration 3 | 10 | 0.143 [0.128–0.148] | 0.768 [0.763–0.771] |
| Ours (PDDL start) | 100K | final | 10 | 0.134 [0.126–0.144] | 0.769 [0.761–0.775] |

