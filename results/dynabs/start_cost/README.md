# PDDL start, Office with random items, cost of each start (results)

Run 2026-12-09. Settings and predictions: `plan/2026-12-09-pddl-start-random-office-start-cost.md`
(committed before any run, 65a9836). All domains deterministic. 70 new runs (`results/dynabs/start_jobs.txt`,
stdout `results/dynabs/start_stdout.txt`, 2 in parallel), no failure; every log kept
(`pddl_start/logs`, `office_random/logs`; rows in `*/raw`, not in git). No LLM call in any run
(1d reads the stored Llama generations; 1p and 1g need none).

Protocol of every run = Table 2: rounds and final training of 100,000 steps, warm start C, domain
schedule, evaluation every 5,000 steps (20 episodes), seeds 3000-3009; Box World with coarsest
tie rule, patience 3, round limit 10. Empty (1g) and LLM (1d) rows with fixed items are the stored
`exp1/warm_c` runs (same protocol), not re-run.

Tables: `summary.md` (per setting), `runs.csv` (per run), script `scripts/dynabs_start_cost.py`.
"To final abstraction": environment steps of the rounds before the abstraction (kept sets) last
changed. "To 0.9": environment steps, rounds and final training counted in order, at the first
evaluation with success >= 0.9. Median (min to max) over 10 seeds.

## 1. PDDL start (condition 1p, 50 runs, `results/dynabs/pddl_start`)

Starting DBNs: `pddl_start/starts.md` (printed before any run). R_o and beta_o depend on the effect
atoms at t+1, encoded as the effect atoms' current-step parents (all preconditions and the action).

| Setting | Final success | Rounds | To final abstraction |
|---|---|---|---|
| Taxi 1 p. | 1.00 (1.00 to 1.00) | 2 (2 to 2) | 100,024 (100,000 to 100,045) |
| Taxi 2 p. | 1.00 (1.00 to 1.00) | 2 (2 to 2) | 100,088 (100,004 to 100,133) |
| Taxi 3 p. | 1.00 (1.00 to 1.00) | 2 (2 to 2) | 100,118 (100,003 to 100,355) |
| Office | 1.00 (1.00 to 1.00) | 2 (2 to 2) | 100,022 (100,001 to 100,083) |
| Box World | 0.90 (0.75 to 0.95) | 4 (4 to 4) | 100,075 (100,015 to 100,167) |

Rounds: the last round changed nothing (Box World: three in a row, patience 3). In every run the
abstraction last changed in round 0's update.

Final DBN against D-FOCI (Table 1 metrics: `--rule function --agent-position`), recall median
[min, max] with R_o, beta_o; in parentheses the same metric for the stored 1d runs of the same
protocol (`pddl_start/recall_1d_warm_c`, which reproduce Table 1's medians):

| Domain | Operator | Recall 1p | (1d) | w/o R_o, beta 1p | (1d) | Extra 1p | (1d) |
|---|---|---|---|---|---|---|---|
| Taxi 1 p. | pickup | 9/11 | (9/11) | 9/9 | (8/9) | 7 | (9) |
| Taxi 2-3 p. | pickup | 10/11 | (9/11) | 8/9 | (8/9) | 8 | (8.5-9) |
| Taxi 1-3 p. | drop | 6/9 | (6/9) | 6/7 | (6/7) | 15 | (11) |
| Office | pickup | 6/8 | (6/8) | 6/6 | (5/6) | 6 | (6) |
| Office | deliver | 6/9 | (6/9) | 6/7 | (6/7) | 11 | (7) |
| Box World | pick_key | 3/9 [3/9, 4/9] | (4/9) | 3/7 | (4/7) | 12 | (21) |
| Box World | unlock | 2/9 [2/9, 2/9] | (4/9) | 2/7 | (4/7) | 23 | (26.5) |

Every Taxi and Office cell is the same in all 10 runs. Per run and per edge:
`pddl_start/recall_1p/{recall_runs.csv,recall_edges.csv,recall.md}`.

Final kept sets against 1d (same seed): Taxi 1 p. 10/10 equal; Taxi 2-3 p. 0/10: pickup also keeps
`in(P,taxi)` and `delivered(P)` from the start (both are false while pickup runs, so, by the reading
of Table 1's dagger, they split no state; not checked here); Office 0/10: 1p's pickup keeps
`at(X,Location)`, `at(agent,Location)`, without 1d's `with(X)`; Box World 6/10 (the other four differ
in `direction`). Box World: `at(agent,Location)`, absent from the PDDL start, is in pick_key's kept
set after round 0's update in 10/10 runs, and in the final kept set in 10/10.

## 2. Office with random item locations (20 runs, `results/dynabs/office_random`)

`DYNABS_OFFICE=random_items` (`domain_config.random_items` = true in every record): items a, b, c,
d, mail and coffee (two cells) on distinct cells drawn every episode; the office fixed.

| Start | `at(X,L) -> with(X)'` added | Rounds | To final abstraction | Final success |
|---|---|---|---|---|
| Empty (1g) | 0/10 (never) | 2 (2 to 2) | 100,176 (100,019 to 100,274) | 0.00 (0.00 to 0.10) |
| LLM (1d) | in the start in 10/10; kept in 10/10 | 2 (2 to 2) | 100,118 (100,027 to 100,207) | 0.25 (0.05 to 0.40) |

Why the empty start does not add it: round 0's update adds `at(agent,Location)` to R_o and beta_o
(proven by single-difference pairs); in the last round the pickup ledger has 138 to 149
"open (hidden)" groups (seed 3000: 26,384 conflicting pairs, all hidden, none proven). The check
proves an edge only from a pair that differs in exactly one variable of the full ground state; with
every item redrawn each episode, two episodes differ in all item positions at once, so no pair
isolates `at(X,L)`. The conflicts are seen; the variable is not named.

LLM start: the final pickup abstraction keeps `at(X,Location)`, `at(agent,Location)`, `with(X)` (and
`delivered(X)` in 3/10); pickup's Q-table has 32,409 to 35,966 entries (fixed items, stored 1d seed 3000: 213). Success in the final training stays between
0.05 and 0.40 at every 20,000-step evaluation, with no rising trend over the 100,000 steps. Whether
a longer final training reaches 0.9 is not checked.

## 3. Cost of each start (environment steps; `summary.md`)

| Setting | Start | To final abstraction | To 0.9 |
|---|---|---|---|
| Taxi 1 p. | empty | 100,612 (100,102 to 100,921) | 110,486 (105,222 to 125,127) |
| | LLM | 100,612 (100,102 to 100,921) | 110,486 (105,222 to 125,127) |
| | PDDL | 100,024 (100,000 to 100,045) | 90,019 (85,006 to 95,016) |
| Taxi 2 p. | empty | 100,399 (100,000 to 100,996) | 105,540 (105,073 to 111,069) |
| | LLM | 100,399 (100,000 to 100,996) | 105,540 (105,073 to 111,069) |
| | PDDL | 100,088 (100,004 to 100,133) | 100,081 (95,001 to 105,317) |
| Taxi 3 p. | empty | 100,000 (100,000 to 200,773) | 105,121 (105,065 to 205,812) |
| | LLM | 100,000 (100,000 to 200,773) | 105,121 (105,065 to 205,812) |
| | PDDL | 100,118 (100,003 to 100,355) | 105,178 (100,142 to 105,597) |
| Office | empty | 100,234 (100,014 to 100,271) | not reached (10/10) |
| | LLM | 100,064 (100,017 to 100,233) | 105,094 (50,032 to 105,355) |
| | PDDL | 100,022 (100,001 to 100,083) | 45,079 (35,055 to 50,071) |
| Box World | empty | 100,116 (100,009 to 100,180) | 122,639 (105,083 to 150,234) |
| | LLM | 100,180 (100,022 to 300,139) | 110,240 (105,113 to 130,134) |
| | PDDL | 100,075 (100,015 to 100,167) | 120,216 (105,086 to 145,138) |
| Office, random items | empty | 100,176 (100,019 to 100,274) | not reached (10/10) |
| | LLM | 100,118 (100,027 to 100,207) | not reached (10/10) |

Taxi empty and LLM are identical run by run: no first LLM proposal in Taxi keeps a variable, so
round 0 trains the same learner (paper, Q3). A value just over 100,000 for "to final abstraction"
means the abstraction changed only in round 0's update (rounds end at the first episode end after
100,000 steps). PDDL reaches 0.9 inside round 0 in Taxi 1 p. (10/10), Taxi 2 p. (3/10) and Office (10/10): its start already keeps every variable the task needs.

## 4. Predictions (plan), held or failed

E-P (PDDL start)
1. Taxi kept sets equal to 1d in >= 9/10 per setting: **held** for 1 p. (10/10), **failed** for 2 and
   3 p. (0/10; extra `in(P,taxi)`, `delivered(P)` in pickup). Success 1.0 median: held. 2 rounds: held
   (no 3-round run).
2. Office success 1.0 in 10/10: **held**.
3. Box World adds `at(agent,L)` in round 0 in 10/10: **held**. Success within 0.10 of 0.85: **held**
   (0.90).
4. Recall: Taxi and Office equal to 1d's median: **failed** for Taxi 2-3 p. pickup (10/11 against
   9/11); held for Taxi 1 p., Office. Box World within one edge: **held** for pick_key (3/9 vs 4/9),
   **failed** for unlock (2/9 vs 4/9).

E-R (random items)
1. Empty start adds the edge in 10/10, round 0: **failed** (0/10; reason in section 2).
2. LLM start keeps it in 10/10: **held**.
3. Median final success >= 0.8 in both: **failed** (0.00 and 0.25).

E-C (cost)
1. Taxi PDDL and LLM need the same steps to the last change as empty in >= 9/10: **held** (one
   round of change in every run; step counts differ by under 1,000 within a round).
2. Office: empty never reaches 0.9 (**held**); LLM and PDDL first reach it in the second round:
   **failed** (PDDL in round 0 in 10/10, median 45,079; LLM in round 0 in the 4 generation-0 runs).
3. Box World PDDL no more steps to the last change than empty (median): **held** (100,075 vs
   100,116).

## 5. Not checked

- Random items: longer final training; a check rule that can name a variable from pairs differing
  in several variables; the PDDL start with random items (not asked).
- That the extra Taxi 2-3 p. kept variables split no state (inferred, not measured).
- Box World 1p recall edges: which D-FOCI edges are lost relative to 1d (per-edge table exists,
  `recall_edges.csv`; not discussed).
