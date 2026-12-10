# Box World D-FOCI vs the RePReL paper (Parts A-C read-only; D after approval)

## A6 prediction (committed before reading the 100K-step table sizes)

Disclosure: earlier on 2026-12-10 I saw the stored Box World runs' Q-table sizes at the END of
their 500K-step growing-batch runs (sum over operators, median): faithful D-FOCI (agent-at as
sensor reading) 1,345; D-FOCI with agent-at as position 6,256; full state 86,045. So this is not
a blind prediction for those numbers. Not yet read: the sizes after the first 100K-step segment
(`segments[0].table_sizes`) of the same runs, which is what A6 asks for.

Prediction for the table size after 100K steps (sum over operators, median over 10 seeds):
full state > 20,000; agent-at as position between 2,000 and 8,000; faithful between 500 and
2,000; ordering full state > position > faithful in 10/10 seeds.
