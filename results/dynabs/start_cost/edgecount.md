# In-scope edge counts of refinement

Stored runs only (Table 2 protocol: `results/dynabs/exp1/warm_c` for ours, add-only and empty; `results/dynabs/pddl_start` for PDDL). Sum over operators, mean over 10 seeds, min–max where seeds differ. Definitions: docstring of `edgecount.py`. Per-run values: `edgecount_runs.csv`.

| Setting | Start | n | (1) At start | (2) Added | (3) Entered scope | (4) Removed | (5) Left scope | (6) Switch +/− | (7) At end |
|---|---|---|---|---|---|---|---|---|---|
| Taxi, 1 passenger | Ours (LLM) | 10 | 2.4 (2–3) | 10 | 6.8 (6–8) | 0.8 (0–2) | 0.4 (0–1) | +0.4 (0–1) / −0.4 (0–1) | 18 |
| Taxi, 1 passenger | Add-only | 10 | 2.4 (2–3) | 9.6 (9–10) | 8.2 (7–11) | 0 | 0 | +0 / −0 | 20.2 (19–23) |
| Taxi, 1 passenger | Empty | 10 | 0 | 13 | 0 | 0 | 0 | — | 13 |
| Taxi, 1 passenger | Empty + action | 10 | 4 | 13 | 0 | 0 | 0 | — | 17 |
| Taxi, 1 passenger | PDDL | 10 | 41 | 1 | 0 | 13 | 9 | — | 20 |
| Taxi, 2 passengers | Ours (LLM) | 10 | 2.4 (2–3) | 10 | 6.5 (6–10) | 0.3 (0–2) | 0.5 (0–4) | +0.4 (0–3) / −0.4 (0–1) | 18.1 (18–19) |
| Taxi, 2 passengers | Add-only | 10 | 2.4 (2–3) | 9.6 (9–10) | 8.2 (7–11) | 0 | 0 | +0 / −0 | 20.2 (19–23) |
| Taxi, 2 passengers | Empty | 10 | 0 | 13 | 0 | 0 | 0 | — | 13 |
| Taxi, 2 passengers | Empty + action | 10 | 4 | 13 | 0 | 0 | 0 | — | 17 |
| Taxi, 2 passengers | PDDL | 10 | 41 | 1 | 0 | 11 | 4 | — | 27 |
| Taxi, 3 passengers | Ours (LLM) | 10 | 2.4 (2–3) | 10 | 6 | 0 | 0 | +0 / −0.4 (0–1) | 18 |
| Taxi, 3 passengers | Add-only | 10 | 2.4 (2–3) | 9.6 (9–10) | 8.2 (7–11) | 0 | 0 | +0 / −0 | 20.2 (19–23) |
| Taxi, 3 passengers | Empty | 10 | 0 | 13 | 0 | 0 | 0 | — | 13 |
| Taxi, 3 passengers | Empty + action | 10 | 4 | 13 | 0 | 0 | 0 | — | 17 |
| Taxi, 3 passengers | PDDL | 10 | 41 | 1 | 0 | 11 | 4 | — | 27 |
| Office | Ours (LLM) | 10 | 20.2 (6–28) | 3.3 (3–4) | 6 (0–18) | 5.3 (4–7) | 8.6 (8–9) | +4.5 (3–6) / −5.1 (3–6) | 15 |
| Office | Add-only | 10 | 20.2 (6–28) | 3.6 (3–4) | 3 (0–8) | 0 | 1.4 (0–2) | +3.6 (3–5) / −5.1 (3–6) | 23.9 (18–27) |
| Office | Empty | 10 | 0 | 6 | 0 | 0 | 0 | — | 6 |
| Office | Empty + action | 10 | 4 | 6 | 0 | 0 | 0 | — | 10 |
| Office | PDDL | 10 | 32 | 0 | 0 | 7 | 8 | — | 17 |
| Box World | Ours (LLM) | 10 | 18.5 (17–21) | 11.7 (8–15) | 8.6 (7–10) | 5.7 (3–7) | 9.5 (7–13) | +3 (0–6) / −2.5 (0–7) | 24.1 (18–29) |
| Box World | Add-only | 10 | 18.5 (17–21) | 12.1 (7–17) | 8.5 (4–12) | 0 | 0.3 (0–1) | +5.4 (0–14) / −2.9 (0–7) | 41.3 (38–47) |
| Box World | Empty | 10 | 0 | 13.6 (12–14) | 0 | 0 | 0 | — | 13.6 (12–14) |
| Box World | Empty + action | 10 | 4 | 13.6 (12–14) | 0 | 0 | 0 | — | 17.6 (16–18) |
| Box World | PDDL | 10 | 40 | 12.8 (11–16) | 0 | 25 | 6 | — | 21.8 (20–25) |

## Identity and lineage checks

(1) + (2) + (3) − (4) − (5) + net (6) = (7) holds in every run (250 runs). In every round, the next round's DBN (or the final DBN) equals the chosen candidate's refined DBN, and round 0 trains on one of the start candidates.

## Final φ_o: empty vs LLM (ours) vs PDDL

Counts are runs out of 10 whose final φ_o is that set.

- **Taxi, 1 passenger, pickup:** identical in all 30 runs: {at(P,Location), at(taxi,Location)}.
- **Taxi, 1 passenger, drop:** identical in all 30 runs: {at(taxi,Location), dest(P,Location)}.
- **Taxi, 2 passengers, pickup:** differs. Common to all: {at(P,Location), at(taxi,Location)}. Differing variables: delivered(P), in(P,taxi).
  - Empty: {at(P,Location), at(taxi,Location)} ×10
  - Ours (LLM): {at(P,Location), at(taxi,Location)} ×10
  - PDDL: {at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)} ×10
- **Taxi, 2 passengers, drop:** identical in all 30 runs: {at(taxi,Location), dest(P,Location)}.
- **Taxi, 3 passengers, pickup:** differs. Common to all: {at(P,Location), at(taxi,Location)}. Differing variables: delivered(P), in(P,taxi).
  - Empty: {at(P,Location), at(taxi,Location)} ×10
  - Ours (LLM): {at(P,Location), at(taxi,Location)} ×10
  - PDDL: {at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)} ×10
- **Taxi, 3 passengers, drop:** identical in all 30 runs: {at(taxi,Location), dest(P,Location)}.
- **Office, pickup:** differs. Common to all: {at(agent,Location)}. Differing variables: at(X,Location), delivered(X), with(X).
  - Empty: {at(agent,Location)} ×10
  - Ours (LLM): {at(X,Location), at(agent,Location), with(X)} ×7; {at(X,Location), at(agent,Location), delivered(X), with(X)} ×3
  - PDDL: {at(X,Location), at(agent,Location)} ×10
- **Office, deliver:** identical in all 30 runs: {at(agent,Location)}.
- **Box World, pick_key:** differs. Common to all: {at(K,Location), at(agent,Location), neighbor(Dir,K)}. Differing variables: direction(K,Dir).
  - Empty: {at(K,Location), at(agent,Location), neighbor(Dir,K)} ×10
  - Ours (LLM): {at(K,Location), at(agent,Location), neighbor(Dir,K)} ×8; {at(K,Location), at(agent,Location), direction(K,Dir), neighbor(Dir,K)} ×2
  - PDDL: {at(K,Location), at(agent,Location), neighbor(Dir,K)} ×8; {at(K,Location), at(agent,Location), direction(K,Dir), neighbor(Dir,K)} ×2
- **Box World, unlock:** differs. Common to all: {at(L,Location), at(agent,Location), neighbor(Dir,L)}. Differing variables: direction(L,Dir).
  - Empty: {at(L,Location), at(agent,Location), direction(L,Dir), neighbor(Dir,L)} ×8; {at(L,Location), at(agent,Location), neighbor(Dir,L)} ×2
  - Ours (LLM): {at(L,Location), at(agent,Location), neighbor(Dir,L)} ×6; {at(L,Location), at(agent,Location), direction(L,Dir), neighbor(Dir,L)} ×4
  - PDDL: {at(L,Location), at(agent,Location), neighbor(Dir,L)} ×8; {at(L,Location), at(agent,Location), direction(L,Dir), neighbor(Dir,L)} ×2
