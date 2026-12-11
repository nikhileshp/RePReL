# Phi compared by partition on a fixed pool

Pool per setting: 20,000 uniform-random steps, seed 77000; the distinct states it visits. Partition-equivalent: every operator groups those states identically. ARI: adjusted Rand index, minimum over operators, median [min–max] over the pairs. Script: `scripts/dynabs_phi_partition.py`.

## P7: k = 64 final phi vs the old burst run's

| setting | start / prompts | N | pairs | same variables | same partition | differ by variables but same partition | min ARI |
|---|---|---|---|---|---|---|---|
| Taxi 2p | LLM start | 25K | 10 | 10 | 10 | 0 of 0 | 1.000 [1.000–1.000] |
| Taxi 2p | PDDL start | 25K | 10 | 4 | 10 | 6 of 6 | 1.000 [1.000–1.000] |
| Taxi 3p | LLM start | 25K | 10 | 6 | 6 | 0 of 4 | 1.000 [0.018–1.000] |
| Taxi 3p | PDDL start | 25K | 10 | 10 | 10 | 0 of 0 | 1.000 [1.000–1.000] |
| Office | LLM start | 25K | 10 | 10 | 10 | 0 of 0 | 1.000 [1.000–1.000] |
| Office | PDDL start | 25K | 10 | 10 | 10 | 0 of 0 | 1.000 [1.000–1.000] |
| Box World | LLM start | 25K | 10 | 5 | 9 | 4 of 5 | 1.000 [0.830–1.000] |
| Box World | LLM start | 100K | 5 | 3 | 5 | 2 of 2 | 1.000 [1.000–1.000] |
| Box World | PDDL start | 25K | 10 | 1 | 10 | 9 of 9 | 1.000 [1.000–1.000] |
| Box World | PDDL start | 100K | 6 | 3 | 6 | 3 of 3 | 1.000 [1.000–1.000] |

P7 per setting and start (pooled over N; held at >= 80%):

- Taxi 2p, LLM start: by variables 10/10 (held); by partition 10/10 (held)
- Taxi 2p, PDDL start: by variables 4/10 (failed); by partition 10/10 (held)
- Taxi 3p, LLM start: by variables 6/10 (failed); by partition 6/10 (failed)
- Taxi 3p, PDDL start: by variables 10/10 (held); by partition 10/10 (held)
- Office, LLM start: by variables 10/10 (held); by partition 10/10 (held)
- Office, PDDL start: by variables 10/10 (held); by partition 10/10 (held)
- Box World, LLM start: by variables 8/15 (failed); by partition 14/15 (held)
- Box World, PDDL start: by variables 4/16 (failed); by partition 16/16 (held)

## Box World, k = 64 runs: final phi vs iteration-1 phi

| setting | start / prompts | N | pairs | same variables | same partition | differ by variables but same partition | min ARI |
|---|---|---|---|---|---|---|---|
| Box World | LLM start | 25K | 10 | 10 | 10 | 0 of 0 | 1.000 [1.000–1.000] |
| Box World | LLM start | 100K | 5 | 5 | 5 | 0 of 0 | 1.000 [1.000–1.000] |
| Box World | PDDL start | 25K | 10 | 10 | 10 | 0 of 0 | 1.000 [1.000–1.000] |
| Box World | PDDL start | 100K | 6 | 6 | 6 | 0 of 0 | 1.000 [1.000–1.000] |

## Box World, old burst runs (the fixed-pool report's runs): final phi vs iteration-1 phi

| setting | start / prompts | N | pairs | same variables | same partition | differ by variables but same partition | min ARI |
|---|---|---|---|---|---|---|---|
| Box World | LLM start | 10K | 10 | 9 | 10 | 1 of 1 | 1.000 [1.000–1.000] |
| Box World | LLM start | 25K | 10 | 10 | 10 | 0 of 0 | 1.000 [1.000–1.000] |
| Box World | LLM start | 50K | 10 | 9 | 10 | 1 of 1 | 1.000 [1.000–1.000] |
| Box World | LLM start | 100K | 10 | 8 | 10 | 2 of 2 | 1.000 [1.000–1.000] |
| Box World | PDDL start | 10K | 10 | 9 | 9 | 0 of 1 | 1.000 [0.317–1.000] |
| Box World | PDDL start | 25K | 10 | 10 | 10 | 0 of 0 | 1.000 [1.000–1.000] |
| Box World | PDDL start | 50K | 10 | 10 | 10 | 0 of 0 | 1.000 [1.000–1.000] |
| Box World | PDDL start | 100K | 10 | 10 | 10 | 0 of 0 | 1.000 [1.000–1.000] |

## P1: final phi across prompts (LLM start, same seed)

No pairs yet (the runs of a second prompt do not exist).

## Box World: Ours' modal final phi vs dfoci_pos and D-FOCI (RePReL)

k = 64 runs at N = 25K and 100K on disk: 31. Modal joint phi (12 runs): pick_key: at(K,Location), at(agent,Location), neighbor(Dir,K); unlock: at(L,Location), at(agent,Location), direction(L,Dir), neighbor(Dir,L).
Modal per operator: pick_key (23 runs): at(K,Location), at(agent,Location), neighbor(Dir,K); unlock (15 runs): at(L,Location), at(agent,Location), direction(L,Dir), neighbor(Dir,L).

| reference | Ours' phi | operator | same partition | ARI | groups (Ours) | groups (reference) | pool states |
|---|---|---|---|---|---|---|---|
| dfoci_pos | modal joint phi | pick_key | yes | 1.000 | 1068 | 1068 | 2415 |
| dfoci_pos | modal joint phi | unlock | yes | 1.000 | 910 | 910 | 1960 |
| dfoci_pos | modal phi per operator | pick_key | yes | 1.000 | 1068 | 1068 | 2415 |
| dfoci_pos | modal phi per operator | unlock | yes | 1.000 | 910 | 910 | 1960 |
| D-FOCI (RePReL) | modal joint phi | pick_key | no | 0.077 | 1068 | 439 | 2415 |
| D-FOCI (RePReL) | modal joint phi | unlock | no | 0.043 | 910 | 225 | 1960 |
| D-FOCI (RePReL) | modal phi per operator | pick_key | no | 0.077 | 1068 | 439 | 2415 |
| D-FOCI (RePReL) | modal phi per operator | unlock | no | 0.043 | 910 | 225 | 1960 |

