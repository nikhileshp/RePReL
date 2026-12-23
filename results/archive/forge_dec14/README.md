# FORGE (Fixed-size Operator abstractions by Refinement, Generation and Evaluation)

Stage 1 refines the lifted DBN on D_o (largo_run). Stage 2, for an operator whose state has
lifted atoms with multiple groundings: drop them; else K rounds of propose (LLM writes code
for new atoms) -> refine again on the same D_o -> test (no counterexample left and a common
optimal action under Q*, i.e. pi*-irrelevant) -> feedback (code errors, step-2
counterexamples, lost-optimal-action cases); fallback drop if the value lost <= delta.
Code: `reprel/forge/proposer/` (README there). The proposer was Claude Haiku, run by hand
(prompt file in, JSON answer out); `propose.py ask` needs ANTHROPIC_API_KEY.

## proposer/
- `boxworld_haiku/` r1-r3: prompts, answers, step-2 output, audits; `final_spec.json`
  (pick_key round 3 + unlock round 2) = the FORGE Box World state.
- `taxi_haiku/` r1-r3 for pickup(P), 3 passengers. Never passed the test (counterexamples
  left in every round, 0% lost optimal action), so FORGE falls back to the drop:
  `forge_state.json` (pickup: at(P), at(taxi); drop: at(taxi), dest(P)).
- `step2/`: step-2 refinement of offset + sensors and of Haiku's round-1 answer.

## runs/ (curves.json + summary.md; Box World 2 boxes unless noted)
| prefix | what |
|---|---|
| haiku_tab_s*, haiku_dqn_s* | FORGE Box World, tabular 3M / DQN 500k (--dqn-relative), zero-shot 3 boxes |
| forge_dqn_warm_*, forge_dqn_scratch_* | FORGE DQN: 500k on 2 then 300k on 3 / 300k on 3 from scratch |
| forge_tab_warm_0, forge_tab_scratch_0 | FORGE tabular: 3M on 2 then 3M on 3 / 3M on 3 from scratch |
| forge_tab_warm_optimistic, forge_tab_warm_long_eps | warm-start variants (warm_variant.py), if present |
| forge_taxi_tab_*, forge_taxi_dqn_* | FORGE Taxi: train 2 passengers, zero-shot 3 and 4, then train on 4 |
| offset_* | offset + sensors (hand-written, Nick), tabular 3M / DQN |
| trimfixed_tab3m_*, plain_tab3m_*, fulltrim_tab3m_* | TRIM fixed-size, TRIM without derived nodes, full TRIM, tabular 3M |
| transfer_tab_{warm,scratch}_* | tabular transfer 2 -> 3 boxes, seed 0 |

Tabular FORGE and offset + sensors give identical curves (same partition of ground states:
neighbor(Dir,K) is a function of the offset).

## audits/
Exact simulator audits (lost optimal action, Q* gap) on 2 and 3 boxes.

## figures/, plots/
Charts sent to Nick on Dec 14 and the scripts that drew them (they read the /tmp run
directories; point them at runs/ to redraw).
