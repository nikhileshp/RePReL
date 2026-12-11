# Part D, spread replay: short summary (stopped at 200 of 320 runs)

**What was run.** One learner per run, never rebuilt, trained online for Ours' own number of
environment steps T; after every online update it made k replay updates drawn uniformly from its
own buffer, k set per run so that the total Q-updates at T equal the matching Ours run's
(Ours' updates / T, about 13-64 per step). Kinds: D-FOCI spread (Box World: the RePReL rule) and
full-state spread; settings Taxi 2p/3p, Office, Box World; N = 10K-100K; seeds 3000-3009.
Plan: `plan/2026-12-10-boxworld-paper-check.md`; script `scripts/dynabs_spread_replay.py`.
200 of 320 runs finished, none failed. New starts were stopped on 2026-12-10 (user) because the
fixed-k batch (`results/dynabs/online_k64/`) supersedes it; the missing cells are mostly N = 10K
and Taxi 3p / Office at 10K-25K.

**Interim table** (runs reaching 0.9 / finished, median steps to 0.9; Ours and D-FOCI growing
batch are the earlier burst-replay runs at the same N). Full table: `report.md`.

| setting | N | D-FOCI growing batch | Ours (LLM start (v1 / reward-parent)) | Ours (PDDL) | D-FOCI spread | full-state spread |
|---|---|---|---|---|---|---|
| Taxi 2p | 25K | 10/10, 31K | 10/10, 56K | 10/10, 31K | 4/4, 20K | 0/4 |
| Taxi 2p | 100K | 10/10, 100K | 10/10, 106K | 10/10, 100K | 10/10, 23K | 0/10 |
| Taxi 3p | 50K | 10/10, 56K | 10/10, 93K | 10/10, 56K | 10/10, 25K | 0/10 |
| Taxi 3p | 100K | 10/10, 105K | 10/10, 105K | 10/10, 105K | 10/10, 23K | 0/10 |
| Office | 50K | 10/10, 45K | 10/10, 55K | 10/10, 45K | 10/10, 10K | 10/10, 85K |
| Office | 100K | 10/10, 45K | 10/10, 105K | 10/10, 45K | 10/10, 10K | 10/10, 75K |
| Box World | 25K | — | 9/10, 70K | 10/10, 68K | 1/10, 160K | 1/10, 170K |
| Box World | 50K | — | 10/10, 73K | 10/10, 75K | 8/10, 208K | 2/10, 218K |
| Box World | 100K | 10/10, 293K | 10/10, 110K | 10/10, 120K | 10/10, 208K | 10/10, 300K |

Ours' LLM start: Taxi v1, Office and Box World reward-parent.

**Predictions** (committed before the runs): 1 (D-FOCI spread rises gradually) failed: jumps of
0.5 or more remain in most cells, from the high replay rate, not from bursts. 2 (Taxi spread
within 10K of growing batch) failed: spread is 11-83K steps faster. 3 (Box World RePReL spread
beats full state) failed overall, held at 25K, 50K and 100K; at 10K one run each, neither reached
0.9.

**Why k = 64 replaced it.** The rate here was tied to Ours' update count, so it differed per
setting and N and was low at small N (Box World 25K: about 13 updates per step, too few for either
abstraction to learn in time). Spreading the budget made D-FOCI 2-10x faster than the burst runs
in Taxi and Office, which showed the comparison was about the replay schedule, not the
abstraction. The follow-up (`plan/2026-12-10-online-replay-k.md`) therefore gives every method
the same fixed per-step schedule (k = 64, chosen in the pilot), including Ours itself.
