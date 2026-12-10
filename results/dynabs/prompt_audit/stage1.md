# Prompt audit, stage 1 (read-only)

Script: `scripts/dynabs_prompt_audit.py`; data: `stage1.json`.

## Prompts behind the stored generations

Model llama3.3:70b, temperature 0.7, 3 distinct DBNs per operator (at most 6 calls), generations g0-g2 (run seed mod 3). Every prompt file below appears verbatim in the prompt that was sent (`transcripts/.../call_000/prompt.txt`), and the stored `prompt_sha256` equals the sha256 of the sent text.

| generation folder | domain | used by | prompt folder | file | sha256 |
|---|---|---|---|---|---|
| llama3.3-70b | grabber | Grabber (Exp 1) | `Generate/prompts/exp1` | `grabber_get.txt` | `97fa39f56a5e19ba` |
| llama3.3-70b | grabber | Grabber (Exp 1) | `Generate/prompts/exp1` | `grabber_predicates.txt` | `49ac29a4ca2fbfb8` |
| llama3.3-70b | grabber | Grabber (Exp 1) | `Generate/prompts/exp1` | `grabber_put.txt` | `bece68f86b45102b` |
| llama3.3-70b | grabber | Grabber (Exp 1) | `Generate/prompts/exp1` | `grabber_rules.txt` | `f2da26ec804fa2ab` |
| | | | | full prompt sent (per operator) | get `64b1a45a2d1590bd`, put `3630844c20feeb87` |
| llama3.3-70b | switches | Switches (Exp 1) | `Generate/prompts/exp1` | `switches_predicates.txt` | `80f2b05238dfe4c0` |
| llama3.3-70b | switches | Switches (Exp 1) | `Generate/prompts/exp1` | `switches_rules.txt` | `4e6655cfb5fa8f00` |
| llama3.3-70b | switches | Switches (Exp 1) | `Generate/prompts/exp1` | `switches_turn_on.txt` | `44c46e0d8675a6bc` |
| | | | | full prompt sent (per operator) | turn_on `efafbbb9083924a4` |
| llama3.3-70b | taxi | Taxi 1p/2p/3p: 1b, 1c, 1d (all Table 2 and Exp 1 LLM runs) | `Generate/prompts/exp1` | `taxi_drop.txt` | `0358eaec789e9f5b` |
| llama3.3-70b | taxi | Taxi 1p/2p/3p: 1b, 1c, 1d (all Table 2 and Exp 1 LLM runs) | `Generate/prompts/exp1` | `taxi_pickup.txt` | `bc8703eeb2e02eb8` |
| llama3.3-70b | taxi | Taxi 1p/2p/3p: 1b, 1c, 1d (all Table 2 and Exp 1 LLM runs) | `Generate/prompts/exp1` | `taxi_predicates.txt` | `c6e3401de5f526df` |
| llama3.3-70b | taxi | Taxi 1p/2p/3p: 1b, 1c, 1d (all Table 2 and Exp 1 LLM runs) | `Generate/prompts/exp1` | `taxi_rules.txt` | `d78308314c14b098` |
| | | | | full prompt sent (per operator) | drop `3bc63b6775f34865`, pickup `5b8df80334151a58` |
| llama3.3-70b-rewardparent | boxworld | Box World: 1b, 1c, 1d | `Generate/prompts/exp1_rewardparent` | `boxworld_pick_key.txt` | `450aefe1151cb72b` |
| llama3.3-70b-rewardparent | boxworld | Box World: 1b, 1c, 1d | `Generate/prompts/exp1_rewardparent` | `boxworld_predicates.txt` | `7846e6c46032fa0e` |
| llama3.3-70b-rewardparent | boxworld | Box World: 1b, 1c, 1d | `Generate/prompts/exp1_rewardparent` | `boxworld_rules.txt` | `a4c79f0ab595b53f` |
| llama3.3-70b-rewardparent | boxworld | Box World: 1b, 1c, 1d | `Generate/prompts/exp1_rewardparent` | `boxworld_unlock.txt` | `a7504c83e4097fd9` |
| | | | | full prompt sent (per operator) | pick_key `6c5ba55b2663d133`, unlock `c21a63d62389fd4a` |
| llama3.3-70b-rewardparent | office | Office fixed and random items: 1b, 1d | `Generate/prompts/exp1_rewardparent` | `office_deliver.txt` | `1d6875ddffebb590` |
| llama3.3-70b-rewardparent | office | Office fixed and random items: 1b, 1d | `Generate/prompts/exp1_rewardparent` | `office_pickup.txt` | `031c05adec9edfee` |
| llama3.3-70b-rewardparent | office | Office fixed and random items: 1b, 1d | `Generate/prompts/exp1_rewardparent` | `office_predicates.txt` | `12c88cfac77248f8` |
| llama3.3-70b-rewardparent | office | Office fixed and random items: 1b, 1d | `Generate/prompts/exp1_rewardparent` | `office_rules.txt` | `63826cbe9cad5db7` |
| | | | | full prompt sent (per operator) | deliver `e47b4032623f8fcc`, pickup `b7bb6c5ef9f88afe` |
| llama3.3-70b-rewardparent | taxi | Taxi 2p/3p follow-up `rewardparent` only (20 runs) | `Generate/prompts/exp1_rewardparent` | `taxi_drop.txt` | `09fc813f2f1d8752` |
| llama3.3-70b-rewardparent | taxi | Taxi 2p/3p follow-up `rewardparent` only (20 runs) | `Generate/prompts/exp1_rewardparent` | `taxi_pickup.txt` | `2b8440eaa2e86042` |
| llama3.3-70b-rewardparent | taxi | Taxi 2p/3p follow-up `rewardparent` only (20 runs) | `Generate/prompts/exp1_rewardparent` | `taxi_predicates.txt` | `c6e3401de5f526df` |
| llama3.3-70b-rewardparent | taxi | Taxi 2p/3p follow-up `rewardparent` only (20 runs) | `Generate/prompts/exp1_rewardparent` | `taxi_rules.txt` | `d78308314c14b098` |
| | | | | full prompt sent (per operator) | drop `1daa99fbed7f49d3`, pickup `e0738fdc293559fe` |

## Parents of R_o (`reward`) and beta_o (`terminated`)

LLM: all 9 candidates (3 generations × 3). PDDL: the 1p start. D-FOCI: the operator's R_o / termination parents as written in the yaml, which are **next-step** variables (D-FOCI names). Key: true parents of `reward` / `done` (the key leaves the action out).

| folder | domain | operator | target | LLM candidates | PDDL | D-FOCI (next step) | answer key |
|---|---|---|---|---|---|---|---|
| llama3.3-70b | grabber | get | reward | 5× `{action, at(X,Pos), held(X)}`<br>3× `{action}`<br>1× `{action, at(X,Pos), at(hand,Pos), held(X)}` | `{action, at(X,Pos), at(hand,Pos), held(X)}` | — | grabber: `{at(X,Pos), at(hand,Pos)}` |
| llama3.3-70b | grabber | get | terminated | 3× `{action}`<br>3× `{action, at(X,Pos), held(X)}`<br>2× `{}`<br>1× `{action, at(X,Pos), held(X), stored(X)}` | `{action, at(X,Pos), at(hand,Pos), held(X)}` | — | grabber: `{at(X,Pos), at(hand,Pos)}` |
| llama3.3-70b | grabber | put | reward | 3× `{action, at(hand,Pos), held(X)}`<br>2× `{at(hand,Pos), held(X), stored(X)}`<br>2× `{action}`<br>2× `{action, at(hand,Pos), held(X), stored(X)}` | `{action, at(hand,Pos), held(X)}` | — | grabber: `{at(hand,Pos)}` |
| llama3.3-70b | grabber | put | terminated | 5× `{action, stored(X)}`<br>1× `{action}`<br>1× `{stored(X)}`<br>1× `{at(hand,Pos), held(X), stored(X)}`<br>1× `{action, at(hand,Pos), held(X), stored(X)}` | `{action, at(hand,Pos), held(X)}` | — | grabber: `{at(hand,Pos)}` |
| llama3.3-70b | switches | turn_on | reward | 6× `{action}`<br>2× `{action, locked(S), on(S)}` | `{action, on(S)}` | — | switches: `{locked(S)}` |
| llama3.3-70b | switches | turn_on | terminated | 7× `{on(S)}`<br>1× `{action, locked(S), on(S)}` | `{action, on(S)}` | — | switches: `{locked(S)}` |
| llama3.3-70b | taxi | drop | reward | 9× `{action}` | `{action, at(taxi,Location), dest(P,Location), in(P,taxi)}` | `{delivered(P)}` | taxi_p1: `{at(taxi,Location), dest(P,Location)}`; taxi_p2: `{at(taxi,Location), dest(P,Location)}`; taxi_p3: `{at(taxi,Location), dest(P,Location)}` |
| llama3.3-70b | taxi | drop | terminated | 7× `{}`<br>2× `{action}` | `{action, at(taxi,Location), dest(P,Location), in(P,taxi)}` | `{delivered(P)}` | taxi_p1: `{at(taxi,Location), dest(P,Location)}`; taxi_p2: `{at(taxi,Location), dest(P,Location)}`; taxi_p3: `{at(taxi,Location), dest(P,Location)}` |
| llama3.3-70b | taxi | pickup | reward | 7× `{action}`<br>1× `{action, at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)}`<br>1× `{action, at(P,Location), at(taxi,Location), in(P,taxi)}` | `{action, at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)}` | `{in(P,taxi)}` | taxi_p1: `{at(P,Location), at(taxi,Location)}`; taxi_p2: `{at(P,Location), at(taxi,Location)}`; taxi_p3: `{at(P,Location), at(taxi,Location)}` |
| llama3.3-70b | taxi | pickup | terminated | 5× `{}`<br>1× `{action}`<br>1× `{delivered(P)}`<br>1× `{action, at(P,Location), delivered(P), in(P,taxi)}`<br>1× `{action, delivered(P)}` | `{action, at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)}` | `{in(P,taxi)}` | taxi_p1: `{at(P,Location), at(taxi,Location)}`; taxi_p2: `{at(P,Location), at(taxi,Location)}`; taxi_p3: `{at(P,Location), at(taxi,Location)}` |
| llama3.3-70b-rewardparent | boxworld | pick_key | reward | 5× `{action}`<br>3× `{action, own(K)}`<br>1× `{action, at(K,Location), at(agent,Location)}` | `{action, at(K,Location), locked(K), own(K)}` | `{own(K)}` | — |
| llama3.3-70b-rewardparent | boxworld | pick_key | terminated | 5× `{own(K)}`<br>2× `{at(K,Location), own(K)}`<br>1× `{action}`<br>1× `{action, own(K)}` | `{action, at(K,Location), locked(K), own(K)}` | `{own(K)}` | — |
| llama3.3-70b-rewardparent | boxworld | unlock | reward | 3× `{action, open(L), own(Key)}`<br>2× `{action, at(L,Location), open(L), own(Key)}`<br>2× `{action, own(Key)}`<br>1× `{action}`<br>1× `{open(L)}` | `{action, at(L,Location), color(Key,Sensed), color(L,Sensed), inside(L,Key), own(Key)}` | `{open(L)}` | — |
| llama3.3-70b-rewardparent | boxworld | unlock | terminated | 3× `{action, open(L), own(Key)}`<br>2× `{action, at(L,Location), open(L), own(Key)}`<br>2× `{open(L)}`<br>2× `{open(L), own(Key)}` | `{action, at(L,Location), color(Key,Sensed), color(L,Sensed), inside(L,Key), own(Key)}` | `{open(L)}` | — |
| llama3.3-70b-rewardparent | office | deliver | reward | 4× `{action, at(agent,Location), with(X)}`<br>2× `{delivered(X), with(X)}`<br>1× `{action, at(X,Location), with(X)}`<br>1× `{}`<br>1× `{at(agent,Location)}` | `{action, at(agent,Location), office(Location), with(X)}` | `{delivered(X)}` | office: `{at(X,Location), at(agent,Location), delivered(X)}` |
| llama3.3-70b-rewardparent | office | deliver | terminated | 5× `{delivered(X)}`<br>3× `{delivered(X), with(X)}`<br>1× `{}` | `{action, at(agent,Location), office(Location), with(X)}` | `{delivered(X)}` | office: `{at(X,Location), at(agent,Location), delivered(X)}` |
| llama3.3-70b-rewardparent | office | pickup | reward | 3× `{action}`<br>2× `{action, at(agent,Location), with(X)}`<br>2× `{at(agent,Location), with(X)}`<br>1× `{action, at(agent,Location)}`<br>1× `{delivered(X), with(X)}` | `{action, at(X,Location), at(agent,Location), with(X)}` | `{with(X)}` | office: `{at(X,Location), at(agent,Location)}` |
| llama3.3-70b-rewardparent | office | pickup | terminated | 3× `{delivered(X), with(X)}`<br>3× `{action}`<br>2× `{action, at(agent,Location)}`<br>1× `{action, delivered(X)}` | `{action, at(X,Location), at(agent,Location), with(X)}` | `{with(X)}` | office: `{at(X,Location), at(agent,Location), delivered(X)}` |
| llama3.3-70b-rewardparent | taxi | drop | reward | 4× `{action}`<br>3× `{action, at(taxi,Location), dest(P,Location), in(P,taxi)}`<br>1× `{at(taxi,Location), delivered(P), in(P,taxi)}`<br>1× `{action, at(P,Location), at(taxi,Location), dest(P,Location), in(P,taxi)}` | `{action, at(taxi,Location), dest(P,Location), in(P,taxi)}` | `{delivered(P)}` | taxi_p1: `{at(taxi,Location), dest(P,Location)}`; taxi_p2: `{at(taxi,Location), dest(P,Location)}`; taxi_p3: `{at(taxi,Location), dest(P,Location)}` |
| llama3.3-70b-rewardparent | taxi | drop | terminated | 6× `{action, at(taxi,Location), dest(P,Location), in(P,taxi)}`<br>2× `{action, at(P,Location), at(taxi,Location), dest(P,Location), in(P,taxi)}`<br>1× `{at(taxi,Location), delivered(P), in(P,taxi)}` | `{action, at(taxi,Location), dest(P,Location), in(P,taxi)}` | `{delivered(P)}` | taxi_p1: `{at(taxi,Location), dest(P,Location)}`; taxi_p2: `{at(taxi,Location), dest(P,Location)}`; taxi_p3: `{at(taxi,Location), dest(P,Location)}` |
| llama3.3-70b-rewardparent | taxi | pickup | reward | 3× `{action, delivered(P), in(P,taxi)}`<br>2× `{action, at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)}`<br>1× `{action, in(P,taxi)}`<br>1× `{delivered(P), in(P,taxi)}`<br>1× `{action}`<br>1× `{action, at(P,Location), in(P,taxi)}` | `{action, at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)}` | `{in(P,taxi)}` | taxi_p1: `{at(P,Location), at(taxi,Location)}`; taxi_p2: `{at(P,Location), at(taxi,Location)}`; taxi_p3: `{at(P,Location), at(taxi,Location)}` |
| llama3.3-70b-rewardparent | taxi | pickup | terminated | 4× `{delivered(P), in(P,taxi)}`<br>2× `{action, delivered(P)}`<br>1× `{action, at(taxi,Location), delivered(P), in(P,taxi)}`<br>1× `{action, at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)}`<br>1× `{action, delivered(P), in(P,taxi)}` | `{action, at(P,Location), at(taxi,Location), delivered(P), in(P,taxi)}` | `{in(P,taxi)}` | taxi_p1: `{at(P,Location), at(taxi,Location)}`; taxi_p2: `{at(P,Location), at(taxi,Location)}`; taxi_p3: `{at(P,Location), at(taxi,Location)}` |
