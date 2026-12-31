# Literature: an abstraction with at least one policy that always arrives, and its smallest refinement

Searched December 30 and 31, 2026, in planning, verification/control/POMDPs, and RL/LLM work. Not a systematic review.
"read": the passage was opened; "summary": seen through a page summary or excerpts; "excerpt": search result only.
Everything has to be opened again before it is cited in the paper.

**P**: some policy on the abstraction reaches the goal with probability 1 from every ground state from which it can be
reached. **M**: the fewest splits of a given abstraction, by features shared by all instances, that give it P.

## Names
| Name | Meaning | Source |
|---|---|---|
| proper policy | reaches the goal surely from every state | Bertsekas and Tsitsiklis 1991 (via their later papers); Cohen et al. 2020, Def. 1 (read) |
| satisficing memoryless policy | guaranteed to reach the goal from every start; acts on the observation only | Littman 1994 (original not readable; Crook and Hayes 2003 read) |
| memoryless almost-sure winning strategy | the same for one initial state | Chatterjee, Chmelik, Davies 2016, arXiv 1511.08456 (read / summary) |
| strong cyclic policy | planning's word for it | Bonet and Geffner 2015 and others |
| pi*-irrelevance | all merged states share an optimal action | Li, Walsh, Littman 2006 (read) |

No name for P as a property of the ABSTRACTION was found in any of the three fields. "Satisficing" usually means "good
enough", so it would mislead. "Goal-reaching abstraction" stays our own, provisional label.

## Closest to M
1. Cui, Xia, Shen, Luo, He, Liang, NeurIPS 2026 (OpenReview 4JHc9P6xNp; earlier arXiv 2602.10485, summary/excerpts): an LLM
   writes an abstraction, a checker tests it on training instances, the LLM repairs it. Sound on these instances. No smallest
   repair seen. **Closest pipeline; full paper to be read first.**
2. Chatterjee, Chmelik, Topcu, ICAPS 2018, arXiv 1710.00675 (read): add at most nu observations for an almost-sure policy.
3. Bulychev et al., ATVA 2012, arXiv 1207.1276 (read): cheapest set of predicates under which a controller wins; timed
   safety games, whole predicates instead of single splits.
4. Mattmueller, Ortlieb, Wacker, KI 2014 (read): fewest observable variables so that a strong cyclic plan exists; 2-EXPTIME-
   complete (plans with memory).
5. Azeem et al., GenPlan 2025 (read): learn a decision tree on small instances, find loops on large ones, repair the POLICY;
   ongoing work without experiments.
6. Heck, Macak, Ceska, Junges, arXiv 2511.08078 (summary): provably smallest decision-tree policy for a set of MDPs, from
   nothing. **Natural baseline and solver.** Also dtPAYNT, CAV 2025, arXiv 2501.10126 (read).
7. Frances, Bonet, Geffner, AAAI 2021 (read); Hofmann, Geffner, IJCAI 2024, arXiv 2404.02499 (read): cheapest features, from
   nothing; the second for strong cyclic policies.
8. Chatterjee, Henzinger, Jhala, Majumdar, arXiv 1207.1373 (read): counterexample-guided splitting of abstract states; no
   smallest result. Dimitrova and Finkbeiner 2008, 2012 (read): new observation predicates from failures, safety.
9. CAT+RL 2023, U-Tree 1995, Uther and Veloso 1998: splits by value statistics, one problem.
10. Drexler et al. 2026, arXiv 2612.08961: an LLM repairs a policy from loops and unhandled states.

## Motivation
- Canonaco et al. 2024, arXiv 2412.02615 (read): an abstraction may lose every proper policy; conditions left open.
- Srivastava et al., AAAI 2015 (read): a concrete strong cyclic policy need not give an abstract one.
- Jong and Stone, IJCAI 2005 (read): enough distinctions to represent the best policy may not be enough to learn it. This is
  what CraftWorld shows with swapping.

## What seems open (inference)
M as a whole: a GIVEN abstraction, LOCAL splits, the FEWEST of them, success from ALL states, relational features and abstract
actions, use on LARGER instances. Checking P: in NP by a reduction to source "memoryless almost-sure winning" (our
argument); hardness of our exact form is not proven.
**Definition, stochastic domains:** "from which the goal can be reached" should become "from which it can be reached with
probability 1"; in our deterministic domains the two are the same.
