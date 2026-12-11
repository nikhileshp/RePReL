# Ours (LLM start) under one prompt across domains: k = 64 runs by prompt version

Status: predictions committed before any run or generation. Not launched; cost estimate given,
waiting for the user's go.

## Why

The main batch (`results/dynabs/online_k64/`) reused each old run's `--starts`: Taxi from
`llama3.3-70b` (prompt v1, `Generate/prompts/exp1`), Office and Box World from
`llama3.3-70b-rewardparent` (`Generate/prompts/exp1_rewardparent`). The paper needs one prompt
across domains: v2 (`Generate/prompts/exp1_v2`).

## Prompt versions (step 0, read-only; `results/dynabs/prompt_audit/versions.md`)

Rules and predicate files are byte-identical in all three; only lines appended at the end of
each operator file differ (nothing removed).

- v1 (`exp1`): Taxi 2026-12-06 (69f742d), Office and Box World added 2026-12-07 (b044492).
  Base text; never says what `terminated` is. Generations exist for Taxi only.
- reward-parent (`exp1_rewardparent`): 2026-12-07 (a0888a2 Taxi; b044492 Office and Box World).
  One line: reward and termination must each have a state-variable parent. Made because v1's
  reward and terminated often had `action` as the only parent. Office and Box World were only
  ever generated with this prompt.
- v2 (`exp1_v2`): 2026-12-10 (477924d, dae0a58). Three lines replacing the requirement: what
  `terminated` means; reward and terminated take the Now variables (and action) that decide
  completion or failure; the operator's own effect is not a useful parent. Same text for every
  operator and environment. Prompt audit `results/dynabs/prompt_audit/stage1.md`.

## Runs (after the main batch, and after Box World v2 g0 and g2 are regenerated)

Same seeds (3000-3009), settings, flags and N as `online_k64` (`--step-replay 64
--epsilon-schedule global`, condition 1d), only `--starts` changed. Folder
`results/dynabs/online_k64_prompts/<prompt>/steps_<N>/`.

1. v2: Taxi 2p, Taxi 3p, Office, Box World x N in {10K, 25K, 50K, 100K} x 10 seeds = 160.
2. Ablation at N in {25K, 100K}: reward-parent for Taxi 2p and 3p (stored generations exist),
   v1 for Office and Box World = 80. **v1 for Office and Box World has no generations**: it
   needs 6 new Llama generations (Office g0-g2, Box World g0-g2) with `Generate/prompts/exp1`.
   Not started; needs the user's go.

Together with `online_k64` this gives every setting under two or three prompts at 25K and 100K.

## Predictions (scored per setting; pairs = the same seed and N under two prompts)

P1. **Final φ agrees across prompts.** For every pair of prompts run on a setting, the final φ
    (every operator's kept set) is equal in >= 80% of seeds, pooled over the N both have.
    Held per setting if every prompt pair reaches 80%.
P2. **Steps to 0.9 within one iteration.** For every setting x N and prompt pair, the medians
    of steps to the first success >= 0.9 (iterations and final training chained) differ by at
    most N. A prompt whose runs reach 0.9 in fewer than half the seeds fails the cell.
    Held per setting if every cell holds.

Expectation before data, from step 0: the start graphs differ mostly in the parents of reward and
terminated (v1 Taxi R/β recall 0.00, reward-parent and v2 0.50-0.83), while refinement rebuilds
those within the first iterations, so P1 and P2 should hold in Taxi and Office. Box World is the
most likely to fail both (its final φ already differs from the old run's in 5/10 LLM-start seeds at
25K, and its start recall is lowest, 0.33-0.50).

## Labels

From now on every table and the explorer name the prompt: "LLM start (v1)", "LLM start
(reward-parent)", "LLM start (v2)".

## Added before any run or generation (2026-12-10, user)

Generations approved, after the main batch, idle machine, one at a time, 1200 s per-call
timeout, stop and report on any timeout: (1) Box World v2 g0, g2; (2) v1 Office g0-g2 and Box
World g0-g2 (prompt `Generate/prompts/exp1`, into `llm/llama3.3-70b`). Lower priority, after a
time estimate and the user's go: v2 g3-g9 for Taxi, Office and Box World, so the v2 condition
has one generation per seed (seed 300k uses g<k>; needs a run option, the default stays
seed mod 3).

P3. **v2 narrows the LLM start's lag in Taxi.** Lag = median steps to 0.9 of Ours (LLM start)
    minus that of Ours (PDDL start), same N (`online_k64` for PDDL). In Taxi 2p and 3p the v2
    lag is smaller than the v1 lag at every N run with both (v1 from `online_k64`). Held if every
    (setting, N) cell holds; a prompt reaching 0.9 in fewer than half the seeds has an infinite
    lag.
P4. **Refinement removes the start's extra edges.** For each prompt, the start's false-positive
    edges (edges of the trained candidate not matching D-FOCI by name, as in `versions.md`) and
    the share of them still in the final DBN. Reported per prompt, setting and generation; the
    prediction is that the share is below 0.5 for every prompt and setting.

Reporting rule for every prompt analysis: per generation (seeds grouped by the generation they
use) as well as the median over the 10 seeds.
