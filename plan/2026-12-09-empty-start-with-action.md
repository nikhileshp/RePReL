# Empty start with the action as parent of R and β, over the restricted node set (2026-12-09)

## Why

In condition `1g` (empty start) two things differ from the LLM (`1d`, `1b`) and PDDL (`1p`)
starts:

1. The DBN is built over the full node set of the operator (`problem.node_sets()`), which also
   has variables about other objects of a role's type (`at(Q,Location)`, `in(Q,taxi)`, ...).
   The LLM and PDDL starts use `restrict(nodes)`, which drops them.
2. It has no edge at all, so no edge from `action`. The edge check never adds or removes an
   edge from `action` (`evaluate.edge_check`: "edges from the action are not checked"; every
   comparison groups rows by the action), so the empty start can never get one, while the
   LLM and PDDL starts bring theirs.

New condition `1g+action`: as `1g` (ties wait, no removal), but over `restrict(nodes)` and
starting from `action -> reward`, `action -> terminated` and nothing else (nothing kept).

The node set of the DBN also decides the logged variables (`loop.py`: the lifters are built
from `dbn.nodes`). Under `restrict`, the other objects' variables are no longer variables;
they go into the row's hidden part (`rows.out_of_scope`), which the full-state pair rule
still sees. So the change can matter beyond the drawing.

## Protocol (Table 2, warm start C; as `results/dynabs/exp1/warm_c` and `pddl_start`)

All settings: `--steps-per-round 100000 --final-steps 100000 --warm-start offline
--final-schedule domain`, seeds 3000–3009. Box World adds `--tie-break coarsest --patience 3
--round-limit 10`. Settings: Taxi 1/2/3 passengers, Office (fixed items), Box World (fixed6).
50 runs, at most 2 at a time. Output `results/dynabs/empty_action/`. No LLM call.

## Predictions (written before any run)

Compared with the stored `1g` run of the same setting and seed:

- **A-P1.** Final φ_o is identical in at least 48 of 50 runs.
- **A-P2.** The final DBN's edges that do not come from `action` are identical in at least 45
  of 50 runs; `action -> reward` and `action -> terminated` are still there at the end in
  50/50 (no removal, and the check never tests them).
- **A-P3.** Where the kept sets are identical in every round, the training is the same, so
  final success equals `1g`'s in at least 45 of 50 runs; median final success per setting
  is equal to `1g`'s (stored `1g` medians: Taxi 1.00 for 1/2/3 passengers, Office 0.00,
  Box World 0.85; Office stays near 0 because φ never gets `with(X)`).
- **A-P4.** Rounds and steps to the final abstraction equal `1g`'s in at least 45 of 50 runs.
- **A-P5.** In-scope edges at the end = `1g`'s + 2 per operator (the two action edges) in the
  runs where A-P2 holds.

A failure of A-P1/A-P2 would point at the hidden part (other objects' variables) changing
what the pair rule proves.

## Report

Per setting: median final success; final φ_o vs `1g`, `1d`, `1p`; in-scope edge counts with
`edgecount.py` (with and without action edges); rounds and steps to the final abstraction.
