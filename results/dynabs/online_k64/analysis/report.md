# Per-step replay main batch (k = 64): runs finished so far

Steps to 0.9: first evaluation with success >= 0.9 (Ours: iterations and final training chained), median [min–max] over the runs that reached it. Updates: totals at the end of the run, median over runs (M = million). Old burst: the same seed's growing-batch run (full_state on). Script: `scripts/dynabs_online_k_report.py`.

## Taxi 2p, N = 10K

| kind | finished | reached 0.9 | steps to 0.9 | old burst steps to 0.9 | updates online / replay / rebuild | iterations | stop | final φ = old |
|---|---|---|---|---|---|---|---|---|
| Ours, LLM start (v1) | 10 | 8/10 | 25.7K [15.6K–36.7K] | 5/10 · 46.1K [35.4K–50.6K] | 0.14M / 8.7M / 0.81M | 3.5 [2–4] | no_change 10 | 3/10 |
| Ours (PDDL) | 10 | 10/10 | 10.2K [10.0K–15.5K] | 10/10 · 25.8K [25.1K–30.9K] | 0.12M / 7.7M / 0.31M | 2 [2–3] | no_change 10 | 3/10 |
| D-FOCI spread k=64 | 10 | 10/10 | 10.1K [5.2K–10.2K] | — | 0.13M / 8.0M / 0.00M | — | — | — |
| Full state spread k=64 | 10 | 0/10 | — | — | 0.13M / 8.1M / 0.00M | — | — | — |

## Taxi 2p, N = 25K

| kind | finished | reached 0.9 | steps to 0.9 | old burst steps to 0.9 | updates online / replay / rebuild | iterations | stop | final φ = old |
|---|---|---|---|---|---|---|---|---|
| Ours, LLM start (v1) | 10 | 10/10 | 30.7K [30.1K–55.7K] | 10/10 · 56.3K [55.0K–76.0K] | 0.18M / 11.2M / 1.50M | 3 [2–4] | no_change 10 | 10/10 |
| Ours (PDDL) | 10 | 10/10 | 10.2K [10.0K–15.2K] | 10/10 · 30.7K [30.4K–35.6K] | 0.16M / 10.4M / 1.13M | 2.5 [2–3] | no_change 10 | 4/10 |
| PDDL, refinement off | 10 | 10/10 | 10.2K [10.0K–15.2K] | — | 0.13M / 8.0M / 0.25M | 1 [1–1] | no_change 10 | — |
| D-FOCI spread k=64 | 10 | 10/10 | 10.1K [5.2K–10.2K] | — | 0.18M / 11.2M / 0.00M | — | — | — |
| Full state spread k=64 | 10 | 0/10 | — | — | 0.18M / 11.2M / 0.00M | — | — | — |

## Taxi 2p, N = 50K

| kind | finished | reached 0.9 | steps to 0.9 | old burst steps to 0.9 | updates online / replay / rebuild | iterations | stop | final φ = old |
|---|---|---|---|---|---|---|---|---|
| Ours, LLM start (v1) | 10 | 10/10 | 55.6K [55.0K–56.0K] | 10/10 · 63.0K [55.2K–105.2K] | 0.20M / 12.8M / 1.51M | 2 [2–3] | no_change 10 | 10/10 |
| Ours (PDDL) | 10 | 10/10 | 10.2K [10.0K–15.2K] | 10/10 · 55.2K [55.1K–55.6K] | 0.20M / 12.8M / 1.50M | 2 [2–3] | no_change 10 | 6/10 |
| D-FOCI spread k=64 | 10 | 10/10 | 10.1K [5.2K–10.2K] | — | 0.20M / 12.9M / 0.00M | — | — | — |
| Full state spread k=64 | 10 | 1/10 | 250.4K [250.4K–250.4K] | — | 0.20M / 12.9M / 0.00M | — | — | — |

## Taxi 2p, N = 100K

| kind | finished | reached 0.9 | steps to 0.9 | old burst steps to 0.9 | updates online / replay / rebuild | iterations | stop | final φ = old |
|---|---|---|---|---|---|---|---|---|
| Ours, LLM start (v1) | 10 | 10/10 | 105.4K [105.2K–106.1K] | 10/10 · 105.5K [105.1K–111.1K] | 0.30M / 19.2M / 3.01M | 2 [2–2] | no_change 10 | 10/10 |
| Ours (PDDL) | 10 | 10/10 | 10.2K [10.0K–15.2K] | 10/10 · 100.1K [95.0K–105.3K] | 0.40M / 25.6M / 6.00M | 3 [2–4] | no_change 9, cycle 1 | 2/10 |
| PDDL, refinement off | 10 | 10/10 | 10.2K [10.0K–15.2K] | — | 0.20M / 12.8M / 1.00M | 1 [1–1] | no_change 10 | — |
| D-FOCI spread k=64 | 10 | 10/10 | 10.1K [5.2K–10.2K] | — | 0.30M / 19.2M / 0.00M | — | — | — |
| Full state spread k=64 | 10 | 10/10 | 275.1K [245.7K–295.0K] | — | 0.30M / 19.2M / 0.00M | — | — | — |

## Taxi 3p, N = 10K

| kind | finished | reached 0.9 | steps to 0.9 | old burst steps to 0.9 | updates online / replay / rebuild | iterations | stop | final φ = old |
|---|---|---|---|---|---|---|---|---|
| Ours, LLM start (v1) | 10 | 2/10 | 30.3K [25.5K–35.1K] | 4/10 · 38.7K [35.5K–40.8K] | 0.12M / 7.7M / 0.30M | 2 [2–5] | no_change 10 | 4/10 |
| Ours (PDDL) | 10 | 10/10 | 10.2K [10.0K–15.4K] | 10/10 · 26.2K [25.1K–35.9K] | 0.12M / 7.7M / 0.30M | 2 [2–2] | no_change 10 | 9/10 |
| D-FOCI spread k=64 | 10 | 10/10 | 10.2K [10.0K–15.3K] | — | 0.13M / 8.3M / 0.00M | — | — | — |
| Full state spread k=64 | 10 | 0/10 | — | — | 0.13M / 8.4M / 0.00M | — | — | — |

## Taxi 3p, N = 25K

| kind | finished | reached 0.9 | steps to 0.9 | old burst steps to 0.9 | updates online / replay / rebuild | iterations | stop | final φ = old |
|---|---|---|---|---|---|---|---|---|
| Ours, LLM start (v1) | 10 | 8/10 | 30.3K [30.1K–80.2K] | 8/10 · 58.3K [55.1K–81.2K] | 0.16M / 10.4M / 1.13M | 2.5 [2–4] | no_change 10 | 6/10 |
| Ours (PDDL) | 10 | 10/10 | 10.2K [10.0K–15.2K] | 10/10 · 36.2K [30.4K–55.8K] | 0.15M / 9.6M / 0.76M | 2 [2–2] | no_change 10 | 10/10 |
| PDDL, refinement off | 10 | 10/10 | 10.2K [10.0K–15.2K] | — | 0.13M / 8.0M / 0.25M | 1 [1–1] | no_change 10 | — |
| D-FOCI spread k=64 | 10 | 10/10 | 10.2K [10.0K–15.3K] | — | 0.18M / 11.3M / 0.00M | — | — | — |
| Full state spread k=64 | 10 | 0/10 | — | — | 0.18M / 11.3M / 0.00M | — | — | — |

## Taxi 3p, N = 50K

| kind | finished | reached 0.9 | steps to 0.9 | old burst steps to 0.9 | updates online / replay / rebuild | iterations | stop | final φ = old |
|---|---|---|---|---|---|---|---|---|
| Ours, LLM start (v1) | 10 | 10/10 | 55.2K [55.0K–106.6K] | 10/10 · 92.6K [55.1K–105.8K] | 0.20M / 12.8M / 1.50M | 2 [2–3] | no_change 10 | 10/10 |
| Ours (PDDL) | 10 | 10/10 | 10.2K [10.0K–15.2K] | 10/10 · 55.6K [55.2K–55.8K] | 0.20M / 12.8M / 1.50M | 2 [2–2] | no_change 10 | 10/10 |
| D-FOCI spread k=64 | 10 | 10/10 | 10.2K [10.0K–15.3K] | — | 0.25M / 16.0M / 0.00M | — | — | — |
| Full state spread k=64 | 10 | 0/10 | — | — | 0.25M / 16.0M / 0.00M | — | — | — |

## Taxi 3p, N = 100K

| kind | finished | reached 0.9 | steps to 0.9 | old burst steps to 0.9 | updates online / replay / rebuild | iterations | stop | final φ = old |
|---|---|---|---|---|---|---|---|---|
| Ours, LLM start (v1) | 10 | 10/10 | 105.2K [105.0K–105.9K] | 10/10 · 105.1K [105.1K–205.8K] | 0.30M / 19.2M / 3.00M | 2 [2–2] | no_change 10 | 10/10 |
| Ours (PDDL) | 10 | 10/10 | 10.2K [10.0K–15.2K] | 10/10 · 105.2K [100.1K–105.6K] | 0.30M / 19.2M / 3.00M | 2 [2–2] | no_change 10 | 10/10 |
| PDDL, refinement off | 10 | 10/10 | 10.2K [10.0K–15.2K] | — | 0.20M / 12.8M / 1.00M | 1 [1–1] | no_change 10 | — |
| D-FOCI spread k=64 | 10 | 10/10 | 10.2K [10.0K–15.3K] | — | 0.30M / 19.2M / 0.00M | — | — | — |
| Full state spread k=64 | 10 | 0/10 | — | — | 0.30M / 19.2M / 0.00M | — | — | — |

## Office, N = 10K

| kind | finished | reached 0.9 | steps to 0.9 | old burst steps to 0.9 | updates online / replay / rebuild | iterations | stop | final φ = old |
|---|---|---|---|---|---|---|---|---|
| Ours, LLM start (reward-parent) | 10 | 9/10 | 15.1K [5.1K–15.3K] | 10/10 · 15.3K [15.1K–20.3K] | 0.12M / 7.7M / 0.30M | 2 [2–2] | no_change 10 | 9/10 |
| Ours (PDDL) | 10 | 10/10 | 5.2K [5.0K–5.2K] | 10/10 · 15.3K [15.1K–20.5K] | 0.12M / 7.7M / 0.30M | 2 [2–2] | no_change 10 | 10/10 |
| D-FOCI spread k=64 | 10 | 10/10 | 5.1K [5.0K–10.1K] | — | 0.12M / 7.7M / 0.00M | — | — | — |
| Full state spread k=64 | 10 | 10/10 | 42.7K [20.0K–70.1K] | — | 0.12M / 7.7M / 0.00M | — | — | — |

## Office, N = 25K

| kind | finished | reached 0.9 | steps to 0.9 | old burst steps to 0.9 | updates online / replay / rebuild | iterations | stop | final φ = old |
|---|---|---|---|---|---|---|---|---|
| Ours, LLM start (reward-parent) | 10 | 10/10 | 30.1K [5.1K–30.3K] | 10/10 · 30.3K [30.0K–30.4K] | 0.15M / 9.6M / 0.75M | 2 [2–2] | no_change 10 | 10/10 |
| Ours (PDDL) | 10 | 10/10 | 5.2K [5.0K–5.2K] | 10/10 · 30.2K [30.0K–30.3K] | 0.15M / 9.6M / 0.75M | 2 [2–2] | no_change 10 | 10/10 |
| PDDL, refinement off | 10 | 10/10 | 5.2K [5.0K–5.2K] | — | 0.13M / 8.0M / 0.25M | 1 [1–1] | no_change 10 | — |
| D-FOCI spread k=64 | 10 | 10/10 | 5.1K [5.0K–10.1K] | — | 0.15M / 9.6M / 0.00M | — | — | — |
| Full state spread k=64 | 10 | 10/10 | 42.7K [20.0K–70.1K] | — | 0.15M / 9.6M / 0.00M | — | — | — |

## Office, N = 50K

| kind | finished | reached 0.9 | steps to 0.9 | old burst steps to 0.9 | updates online / replay / rebuild | iterations | stop | final φ = old |
|---|---|---|---|---|---|---|---|---|
| Ours, LLM start (reward-parent) | 10 | 10/10 | 55.1K [5.1K–55.3K] | 10/10 · 55.3K [50.0K–55.4K] | 0.20M / 12.8M / 1.50M | 2 [2–2] | no_change 10 | 10/10 |
| Ours (PDDL) | 10 | 10/10 | 5.2K [5.0K–5.2K] | 10/10 · 45.1K [35.1K–50.1K] | 0.20M / 12.8M / 1.50M | 2 [2–2] | no_change 10 | 10/10 |
| D-FOCI spread k=64 | 10 | 10/10 | 5.1K [5.0K–10.1K] | — | 0.20M / 12.8M / 0.00M | — | — | — |
| Full state spread k=64 | 10 | 10/10 | 42.7K [20.0K–70.1K] | — | 0.20M / 12.8M / 0.00M | — | — | — |

## Office, N = 100K

| kind | finished | reached 0.9 | steps to 0.9 | old burst steps to 0.9 | updates online / replay / rebuild | iterations | stop | final φ = old |
|---|---|---|---|---|---|---|---|---|
| Ours, LLM start (reward-parent) | 10 | 10/10 | 105.2K [5.1K–105.3K] | 10/10 · 105.1K [50.0K–105.4K] | 0.30M / 19.2M / 3.00M | 2 [2–2] | no_change 10 | 10/10 |
| Ours (PDDL) | 10 | 10/10 | 5.2K [5.0K–5.2K] | 10/10 · 45.1K [35.1K–50.1K] | 0.30M / 19.2M / 3.00M | 2 [2–2] | no_change 10 | 10/10 |
| PDDL, refinement off | 10 | 10/10 | 5.2K [5.0K–5.2K] | — | 0.20M / 12.8M / 1.00M | 1 [1–1] | no_change 10 | — |
| D-FOCI spread k=64 | 10 | 10/10 | 5.1K [5.0K–10.1K] | — | 0.30M / 19.2M / 0.00M | — | — | — |
| Full state spread k=64 | 10 | 10/10 | 42.7K [20.0K–70.1K] | — | 0.30M / 19.2M / 0.00M | — | — | — |

## Box World, N = 10K

| kind | finished | reached 0.9 | steps to 0.9 | old burst steps to 0.9 | updates online / replay / rebuild | iterations | stop | final φ = old |
|---|---|---|---|---|---|---|---|---|
| Ours, LLM start (reward-parent) | 10 | 10/10 | 40.1K [15.2K–80.4K] | 8/10 · 45.5K [35.1K–70.3K] | 0.14M / 9.0M / 1.01M | 4 [4–6] | no_change 10 | 3/10 |
| Ours (PDDL) | 10 | 10/10 | 42.7K [15.1K–80.3K] | 10/10 · 45.2K [30.2K–100.3K] | 0.14M / 9.0M / 1.01M | 4 [4–5] | no_change 10 | 1/10 |
| D-FOCI spread k=64 | 10 | 10/10 | 70.0K [45.0K–135.0K] | — | 0.14M / 9.0M / 0.00M | — | — | — |
| Full state spread k=64 | 10 | 2/10 | 125.1K [115.1K–135.1K] | — | 0.14M / 9.0M / 0.00M | — | — | — |

## Box World, N = 25K

| kind | finished | reached 0.9 | steps to 0.9 | old burst steps to 0.9 | updates online / replay / rebuild | iterations | stop | final φ = old |
|---|---|---|---|---|---|---|---|---|
| Ours, LLM start (reward-parent) | 10 | 10/10 | 42.7K [30.2K–105.2K] | 9/10 · 70.2K [50.2K–115.3K] | 0.20M / 12.8M / 2.50M | 4 [4–4] | no_change 10 | 5/10 |
| Ours (PDDL) | 10 | 10/10 | 47.6K [30.1K–90.2K] | 10/10 · 67.7K [55.1K–80.1K] | 0.20M / 12.8M / 2.51M | 4 [4–4] | no_change 10 | 1/10 |
| PDDL, refinement off | 10 | 0/10 | — | — | 0.18M / 11.2M / 1.51M | 3 [3–3] | no_change 10 | — |
| D-FOCI spread k=64 | 10 | 10/10 | 70.0K [45.0K–135.0K] | — | 0.20M / 12.8M / 0.00M | — | — | — |
| Full state spread k=64 | 10 | 7/10 | 200.1K [115.1K–200.4K] | — | 0.20M / 12.8M / 0.00M | — | — | — |

## Box World, N = 50K

| kind | finished | reached 0.9 | steps to 0.9 | old burst steps to 0.9 | updates online / replay / rebuild | iterations | stop | final φ = old |
|---|---|---|---|---|---|---|---|---|
| Ours, LLM start (reward-parent) | 10 | 10/10 | 62.6K [55.1K–80.1K] | 10/10 · 72.6K [55.1K–125.2K] | 0.45M / 28.8M / 14.01M | 7 [6–8] | no_change 10 | 3/10 |
| Ours (PDDL) | 10 | 10/10 | 62.6K [55.1K–95.2K] | 10/10 · 75.2K [55.1K–110.2K] | 0.30M / 19.2M / 5.00M | 4 [4–4] | no_change 10 | 3/10 |
| D-FOCI spread k=64 | 10 | 10/10 | 70.0K [45.0K–135.0K] | — | 0.30M / 19.2M / 0.00M | — | — | — |
| Full state spread k=64 | 10 | 10/10 | 202.6K [115.1K–250.1K] | — | 0.30M / 19.2M / 0.00M | — | — | — |

## Box World, N = 100K

| kind | finished | reached 0.9 | steps to 0.9 | old burst steps to 0.9 | updates online / replay / rebuild | iterations | stop | final φ = old |
|---|---|---|---|---|---|---|---|---|
| Ours, LLM start (reward-parent) | 10 | 10/10 | 115.1K [105.0K–130.0K] | 10/10 · 110.2K [105.1K–130.1K] | 0.70M / 44.8M / 21.01M | 6 [6–9] | no_change 10 | 8/10 |
| Ours (PDDL) | 10 | 10/10 | 112.6K [105.1K–130.0K] | 10/10 · 120.2K [105.1K–145.1K] | 0.50M / 32.0M / 10.00M | 4 [4–4] | no_change 10 | 4/10 |
| PDDL, refinement off | 10 | 0/10 | — | — | 0.40M / 25.6M / 6.01M | 3 [3–3] | no_change 10 | — |
| D-FOCI spread k=64 | 10 | 10/10 | 70.0K [45.0K–135.0K] | — | 0.50M / 32.0M / 0.00M | — | — | — |
| Full state spread k=64 | 10 | 10/10 | 202.6K [115.1K–250.1K] | — | 0.50M / 32.0M / 0.00M | — | — | — |

