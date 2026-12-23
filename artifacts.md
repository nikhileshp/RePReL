# Artifacts (claude.ai)

Private to the owner; each link opens only for the owner's account. Newest first.

## Interactive result pages

| Page | Link | What it shows | Built by |
|---|---|---|---|
| Success curves explorer | https://claude.ai/artifact/82smY1LXCrfau4XqSk4jKM | Success vs training trajectories or environment steps for every stored loop run (1,090 runs). Choose the setting; add lines by experiment, steps per round N, start, language model and warm start; add the matched-budget baselines (full state, D-FOCI, LLM only); final training with the domain or fitted schedule, or rounds only. Presets for Table 2, the N sweep and the starts. Tab "full_state on vs off, by N": one panel per N (10K-100K) on shared axes, colour = start, solid on / dashed off, median with min-max band, individual seeds, round-boundary ticks, dot at the median's first 0.9, replay-control baselines as overlay, table of final success / steps to 0.9 / area (median [min-max]); link `#c:<state>`. The view is kept in the link. | `results/archive/dynabs/curves_explorer/make_data.py` + `template.html` |
| DBN of every run, stage by stage | https://claude.ai/artifact/A2fQFb3TKWZGLdT1ccyzrC | Every operator's DBN at the start, after each iteration and at the end, with in-scope edge counts, for 530 stored runs plus the `full_state` off replays (experiment "REPLAY, full_state off"; every stage also shows the conflicts left, under both rules, and each operator has a table of mean conflicts left per iteration, stored vs replay, from `scripts/dynabs_fullstate_conflicts.py`, `#fullstate-off~<setting>~<start>~<seed>`; refinement re-run on the stored logs, no training; from `results/archive/dynabs/fullstate_replay/off`): Table 2 protocol (1g, 1g+action, 1d, 1b, 1p; Office with random items), the N sweep (N = 2,000 to 100,000) and the follow-ups at N = 10,000 and 25,000 (patience 3, 1c, reward-parent prompt, round-0 largest). Experiment "full_state on vs off, N = 10K-100K" (1,200 runs, N and full_state selectors, `#fsn-<N>-<on|off>~<setting>~<start>~<seed>`); "side by side with": two final DBNs of the same setting and seed, edges only in one drawn in its colour; every fullstate_n and Table 2 run shows, per operator, the final φ, groups, rows per group and conflicts left on its final-training rows (`scripts/dynabs_fullstate_n_final.py`). Links: `#<setting>-<start>-<seed>` for Table 2 runs, `#<experiment>~<setting>~<start>~<seed>` otherwise (e.g. `#sweep-2000~taxi_p3~1g~3000`). | `results/archive/dynabs/start_cost/dbn_graphs/make_graphs.py` + `template.html` |

## Slides and documents

| Title | Link |
|---|---|
| Learning Abstractions through LLM-Guided Refinement v2 (slides) | https://claude.ai/artifact/JMybXGJg3Qgtqd4T4Wo4uT |
| Learning Abstractions through LLM-Guided Refinement, for Prof. Tadepalli (slides) | https://claude.ai/artifact/GV1iZCEUSbEfvTNe8AoVZW |
| Grounding influence statements for an operator instance (doc) | https://claude.ai/artifact/4dgpXD9ZcudbZiKp6kWirk |
| Constructing Dynamic Abstractions (slides) | https://claude.ai/artifact/BffwZmbAnXVkgfy2GW8P3Y |
| GOCI port: Problem statement and status (slides) | https://claude.ai/artifact/8aVsXW7iKULXpa5ZGG8vAK |
| GOCI Replication and Concept Hierarchies: Update (slides) | https://claude.ai/artifact/7xvqnDMiUSkB7sJkdwywvi |
| ARM-FM and RePReL (slides) | https://claude.ai/artifact/7ez6G99X8bqJnULbDCKMt8 |

## Updating a page

Rebuild from the repository root, then republish the `site/` folder's `index.html` and
`data.json` to the same artifact:

    uv run python results/archive/dynabs/curves_explorer/make_data.py
    uv run python results/archive/dynabs/start_cost/dbn_graphs/make_graphs.py
