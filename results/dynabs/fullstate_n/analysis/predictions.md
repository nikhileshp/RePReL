# Scoring against `plan/2026-12-10-fullstate-off-training.md`

600 on/off pairs (3 starts × 5 settings × 4 N × 10 seeds), all finished. Means are over 10 seeds.

| | prediction | result | verdict |
|---|---|---|---|
| P1a | round-0 rows identical on vs off | 1200/1200 (pair, operator) | holds |
| P1b | round-0 decision off = replay's | every candidate's refined DBN equal in 280/280 (run, op); picked index differs in 26/280, because the replay copies the `on` pick and never re-ranks | holds for refinement; the clause compared against a pick the replay never makes |
| P2 Office | off has at(X,L)→reward ≥9/10; on ≤1/10 for Empty+action | off 10/10 everywhere; on 0/10 for Ours and Empty+action, 10/10 for PDDL | holds |
| P2 Taxi | off has dest(P,L)→reward ≥7/10 at N≥25K; on 0/10 | on 0/10 everywhere; off 8–10/10, except PDDL p2 at 100K: 4/10 | holds except one cell |
| P2 Box World | off ≥1.5× on's in-scope edges, every N | 1.68–2.52×, except Empty+action at 10K: 1.38× | holds except one cell |
| P2 drop/deliver | same edges in ≥9/10 | fails at 10K for Taxi (Ours / Empty+action, 4–7/10) and random Office deliver up to 50K (0–8/10) | fails at small N |
| P3 | logs differ from round 1 in all five settings | differ in all five; Office round 1 identical in 40/60 | holds |
| P3 | distinct states within 20% | Box World on has 17–38% more from round 1 (higher at higher N); Taxi p3 25K round 2 is 927 vs 3900 on 4 rows | fails in Box World |
| P3 | ε identical except through episodes | the schedule is identical; Box World on runs 2–4× more episodes (100K: ε 0.01 vs 0.43–0.51) | holds as stated |
| P4 Office E+a | off ≥0.1 above on, every N | 0.01–0.14 → 1.00 | holds |
| P4 Office Ours/PDDL | within 0.05 | equal (1.00) | holds |
| P4 Taxi | within 0.05 at 100K; at 10K off lower or equal | 100K equal (1.00); at 10K off is **higher** for Ours / E+a (p2 0.50→0.76, p3 0.40→0.58) and lower for PDDL (1.00→0.83 / 0.77) | 100K holds; 10K fails for Ours and E+a |
| P4 Box World | off lower at every N; ≥0.1 lower at 10K and 25K | lower everywhere except E+a 25K (0.59→0.61); 10K: −0.27 to −0.32; 25K: Ours −0.25, PDDL −0.19, E+a +0.02 | holds except E+a 25K |
| P5 | Box World edge gap grows with N | E+a 1.38→2.52, PDDL 1.89→2.26, Ours 1.68→2.15 (not monotone) | roughly holds |
| P5 | success rises with N | on and off rise in Box World (off 0.42–0.48 → 0.71–0.74); Taxi saturates by 50K; random Office stays ≤0.26 | holds |

Random Office (no prediction): Empty + action off rises to 0.21 at 100K, on stays at 0.00–0.02;
Ours and PDDL are equal between modes (0.23–0.26 at 100K).
