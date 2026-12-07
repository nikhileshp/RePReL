# Sweep follow-ups (README 3c)

Taxi 2 and 3 passengers, seeds 3000-3004. Definitions in `scripts/dynabs_exp1_followups.py` and `scripts/dynabs_exp1_sweep.py`.

## 1. patience3 next to the sweep's rule

| setting | steps per round | cond. | rule | missing at end (total; runs with any) | rounds (median; range) | last log: rows, median | last log: (ground state, action) pairs, median | success, fitted, median |
|---|---|---|---|---|---|---|---|---|
| taxi_p2 | 10,000 | 1b | stop at the first quiet round | 8; 2 | 3; 2-5 | 10,281 | 4,591 | 1 |
| taxi_p2 | 10,000 | 1b | patience 3, cap 10 | 0; 0 | 6; 5-9 | 10,578 | 4,557 | 1 |
| taxi_p2 | 10,000 | 1g | stop at the first quiet round | 8; 2 | 3; 2-5 | 10,281 | 4,591 | 1 |
| taxi_p2 | 10,000 | 1g | patience 3, cap 10 | 0; 0 | 6; 5-9 | 10,578 | 4,557 | 1 |
| taxi_p2 | 25,000 | 1b | stop at the first quiet round | 2; 1 | 2; 2-4 | 25,115 | 10,053 | 1 |
| taxi_p2 | 25,000 | 1b | patience 3, cap 10 | 0; 0 | 5; 4-6 | 25,394 | 10,241 | 1 |
| taxi_p2 | 25,000 | 1g | stop at the first quiet round | 2; 1 | 2; 2-4 | 25,115 | 10,053 | 1 |
| taxi_p2 | 25,000 | 1g | patience 3, cap 10 | 0; 0 | 5; 4-6 | 25,394 | 10,241 | 1 |
| taxi_p3 | 10,000 | 1b | stop at the first quiet round | 17; 5 | 2; 2-3 | 10,000 | 3,497 | 0 |
| taxi_p3 | 10,000 | 1b | patience 3, cap 10 | 10; 4 | 6; 4-10 | 10,000 | 4,335 | 0 |
| taxi_p3 | 10,000 | 1g | stop at the first quiet round | 18; 5 | 2; 2-3 | 10,000 | 3,497 | 0 |
| taxi_p3 | 10,000 | 1g | patience 3, cap 10 | 12; 4 | 5; 4-10 | 10,000 | 4,200 | 0 |
| taxi_p3 | 25,000 | 1b | stop at the first quiet round | 4; 2 | 3; 2-4 | 25,748 | 10,927 | 1 |
| taxi_p3 | 25,000 | 1b | patience 3, cap 10 | 2; 1 | 6; 4-8 | 25,446 | 11,263 | 1 |
| taxi_p3 | 25,000 | 1g | stop at the first quiet round | 4; 2 | 3; 2-4 | 25,748 | 10,927 | 1 |
| taxi_p3 | 25,000 | 1g | patience 3, cap 10 | 2; 1 | 6; 4-8 | 25,446 | 11,263 | 1 |

## 2. Round-0 choice (a) and the prompt variant (a)+(b), per run

Missing edges at the end. 1b and 1g: the sweep's runs (stop at the first quiet round); the variants use the same rule.

| setting | steps per round | seed | generation | 1g | 1b | (a) round 0: largest kept set | (a)+(b) prompt variant |
|---|---|---|---|---|---|---|---|
| taxi_p2 | 10,000 | 3000 | 0 | 4 | 4 | 4 | 0 |
| taxi_p2 | 10,000 | 3001 | 1 | 0 | 0 | 0 | 2 |
| taxi_p2 | 10,000 | 3002 | 2 | 0 | 0 | 2 | 0 |
| taxi_p2 | 10,000 | 3003 | 0 | 0 | 0 | 0 | 0 |
| taxi_p2 | 10,000 | 3004 | 1 | 4 | 4 | 4 | 2 |
| taxi_p2 | 25,000 | 3000 | 0 | 2 | 2 | 2 | 0 |
| taxi_p2 | 25,000 | 3001 | 1 | 0 | 0 | 0 | 0 |
| taxi_p2 | 25,000 | 3002 | 2 | 0 | 0 | 0 | 0 |
| taxi_p2 | 25,000 | 3003 | 0 | 0 | 0 | 0 | 0 |
| taxi_p2 | 25,000 | 3004 | 1 | 0 | 0 | 0 | 0 |
| taxi_p3 | 10,000 | 3000 | 0 | 4 | 4 | 4 | 2 |
| taxi_p3 | 10,000 | 3001 | 1 | 4 | 4 | 4 | 0 |
| taxi_p3 | 10,000 | 3002 | 2 | 4 | 3 | 3 | 1 |
| taxi_p3 | 10,000 | 3003 | 0 | 2 | 2 | 2 | 1 |
| taxi_p3 | 10,000 | 3004 | 1 | 4 | 4 | 4 | 3 |
| taxi_p3 | 25,000 | 3000 | 0 | 0 | 0 | 0 | 0 |
| taxi_p3 | 25,000 | 3001 | 1 | 2 | 2 | 2 | 0 |
| taxi_p3 | 25,000 | 3002 | 2 | 0 | 0 | 0 | 0 |
| taxi_p3 | 25,000 | 3003 | 0 | 2 | 2 | 2 | 0 |
| taxi_p3 | 25,000 | 3004 | 1 | 0 | 0 | 0 | 0 |

## 3. 1c (LLM tie-break)

Ties are non-singleton conflict sets.

| setting | steps per round | runs | non-singleton conflict sets seen / left open | LLM picks: right / wrong | confirmed / replaced / unconfirmed | tie-break calls (unreadable) | rounds (median; range) | missing at end | 1b at the same budget: non-singleton conflict sets seen / left open, missing |
|---|---|---|---|---|---|---|---|---|---|
| taxi_p2 | 10,000 | 5 | 6 / 0 | 3 / 3 | 0 / 0 / 6 | 18 (0) | 4; 3-4 | 3 | 6 / 4, 8 |
| taxi_p3 | 10,000 | 5 | 2 / 0 | 1 / 1 | 0 / 0 / 2 | 6 (0) | 2; 2-3 | 16 | 2 / 0, 17 |
| taxi_p2 | 25,000 | 5 | 6 / 0 | 3 / 3 | 0 / 3 / 3 | 18 (0) | 3; 2-3 | 0 | 6 / 2, 2 |
| taxi_p3 | 25,000 | 5 | 4 / 0 | 2 / 2 | 0 / 2 / 2 | 12 (0) | 4; 2-5 | 0 | 4 / 2, 4 |

Picks (final candidates):

- 1c_taxi_p2_3000 pickup: reward <- at(P,Location) of ['at(P,Location)', 'dest(P,Location)']: right, unconfirmed
- 1c_taxi_p2_3000 pickup: terminated <- dest(P,Location) of ['at(P,Location)', 'dest(P,Location)']: wrong, unconfirmed
- 1c_taxi_p2_3003 pickup: reward <- at(P,Location) of ['at(P,Location)', 'dest(P,Location)']: right, unconfirmed
- 1c_taxi_p2_3003 pickup: terminated <- dest(P,Location) of ['at(P,Location)', 'dest(P,Location)']: wrong, unconfirmed
- 1c_taxi_p2_3004 pickup: reward <- at(P,Location) of ['at(P,Location)', 'dest(P,Location)']: right, unconfirmed
- 1c_taxi_p2_3004 pickup: terminated <- dest(P,Location) of ['at(P,Location)', 'dest(P,Location)']: wrong, unconfirmed
- 1c_taxi_p3_3003 pickup: reward <- at(P,Location) of ['at(P,Location)', 'dest(P,Location)']: right, unconfirmed
- 1c_taxi_p3_3003 pickup: terminated <- dest(P,Location) of ['at(P,Location)', 'dest(P,Location)']: wrong, unconfirmed
- 1c_taxi_p2_3000 pickup: reward <- at(P,Location) of ['at(P,Location)', 'dest(P,Location)']: right, unconfirmed
- 1c_taxi_p2_3000 pickup: terminated <- dest(P,Location) of ['at(P,Location)', 'dest(P,Location)']: wrong, replaced
- 1c_taxi_p2_3003 pickup: reward <- at(P,Location) of ['at(P,Location)', 'dest(P,Location)']: right, unconfirmed
- 1c_taxi_p2_3003 pickup: terminated <- dest(P,Location) of ['at(P,Location)', 'dest(P,Location)']: wrong, replaced
- 1c_taxi_p2_3004 pickup: reward <- at(P,Location) of ['at(P,Location)', 'dest(P,Location)']: right, unconfirmed
- 1c_taxi_p2_3004 pickup: terminated <- dest(P,Location) of ['at(P,Location)', 'dest(P,Location)']: wrong, replaced
- 1c_taxi_p3_3001 pickup: reward <- at(P,Location) of ['at(P,Location)', 'dest(P,Location)']: right, unconfirmed
- 1c_taxi_p3_3001 pickup: terminated <- dest(P,Location) of ['at(P,Location)', 'dest(P,Location)']: wrong, replaced
- 1c_taxi_p3_3003 pickup: reward <- at(P,Location) of ['at(P,Location)', 'dest(P,Location)']: right, unconfirmed
- 1c_taxi_p3_3003 pickup: terminated <- dest(P,Location) of ['at(P,Location)', 'dest(P,Location)']: wrong, replaced

## 4. Reference rows, fitted schedule

| abstraction | passengers | runs | success with the domain's schedule (min / median / max) | with the fitted schedule (min / median / max) |
|---|---|---|---|---|
| hand-written D-FOCI | 1 | 10 | 0.9 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 |
| hand-written D-FOCI | 2 | 10 | 0.75 / 0.9 / 1.0 | 1.0 / 1.0 / 1.0 |
| hand-written D-FOCI | 3 | 10 | 0.3 / 0.825 / 0.95 | 0.95 / 1.0 / 1.0 |
| full ground state | 1 | 10 | 0.0 / 0.15 / 0.35 | 0.15 / 0.25 / 0.4 |
| full ground state | 2 | 10 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| full ground state | 3 | 10 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.05 |

