# LESR as a baseline: adapted and original

Asked by Nick, Dec 30, 21:55 UTC: "Do both original and adapted version. I want to compare". LESR = Wang et al., "LLM-Empowered
State Representation for Reinforcement Learning", ICML 2024, arXiv 2407.13237. Written before any call.

LESR in one line: the LLM writes extra state features and an intrinsic reward, a policy network is trained for each of K = 6
candidates, and the LLM is told each one's reward and the Lipschitz constant of every feature (I = 3 rounds).

## Adapted version (code: same_lesr.py, written from the paper)

| | Ours | Adapted LESR |
|---|---|---|
| Prompt, facts, model, rounds, first round, sampled data, Q-values | as saved | the same |
| Goal in the prompt | some abstract action optimal in every abstract state | as much reward per episode as possible |
| Told about earlier candidates | unsafe share, Q-value error, counterexamples | reward per episode on the training maps, Lipschitz constant of every state feature |
| Order of earlier candidates | safe first | most reward first |

- **Lipschitz constant:** the paper has a version for rewards that come only at the end ("LESR with Discounted Return"), which
  is used here, with the formula of their code (commit 5ebab422): sort an episode's states by the feature and take the
  largest |change of the return| / (|change of the feature| + .01) between neighbors. Two states with the same value and
  different returns therefore give a large constant. Averaged over episodes (their code: a running average with weight .005 on
  the immediate reward; it has no version for the discounted return). Words are numbered in the order of their first occurrence.
- **Left out:** the intrinsic reward (all methods here share the same sampled data and Q-values), the raw state next to the
  features (it grows with the map), the separate call in which the LLM writes suggestions, the code of the earlier candidates (our prompt
  shows the features' names), and K = 6 (4 here, as ours).
- **Calls:** 16 operators x 5 runs x rounds 2 and 3 = 160 Haiku calls.
- **Main number:** whole task on the "fresh" maps, ours minus adapted LESR with the same pick rule (no_feedback/FINAL_TEST.md:
  success on the validation maps), 95% interval over runs and maps.

    bash results/studies/lesr/run.sh 4

## Original version

Their code (github.com/thu-rllab/LESR, commit 5ebab422, no license: run from its own folder, not copied here), their prompts,
their loop: K = 6, I = 3, the state with the new features appended, the intrinsic reward, TD3. **Size (Nick, Dec 30, 22:40 UTC, card):
Gold Miner and CraftWorld**, 3 runs each: 2 x 3 x 21 = 126 Haiku calls when every answer works, at most 160 with their retries.
What has to change in any case, and has to be named in the paper:

- **Actions.** Their TD3 has continuous actions only. The network gives one score per ground action of the map, and the
  applicable action with the highest score is taken.
- **State.** A numeric vector of the whole map with one entry per fact (fixed map size and number of objects), one line of text
  per entry, and the whole task with no operators, as LESR has none.
- **LLM.** Haiku in place of gpt-4-1106-preview, as for all our LLM methods. 21 calls per domain and run.
- **Steps.** 800k steps for each of 18 candidates and 5 x 1M at the end take about 56 core-hours per domain and run on this PC
  (10 ms per step, measured on their Swimmer), so fewer steps: 100k per candidate and 3 x 300k at the end, about 7.5 core-hours.
- **Test.** New maps of the training size, the whole task; ours is scored on the same maps. Environment steps are reported for
  both (LESR: 1.8M in the search). No number for larger maps.

Fixed before any run:

- **Reward and data.** The reward of the whole task as in our environment, no shaping of ours. The training maps are ours, one
  drawn at every reset. The hidden layers, learning rates, noise and intrinsic reward weight stay as in their code.
- **Without the LLM.** The same TD3 on the plain state (300k steps, 3 seeds per domain, no call). LESR's own paper compares with it. If both
  stay at 0, the learner with this few steps is the likely reason, and we say so and do not write that LESR's features fail.
- **Test maps.** 32 maps of the training size with up to 3 starts, seeds not used anywhere else, whole task within 300 steps.
  Ours (picks held_0 to held_4), and random applicable actions, on the same maps. Final networks as they are at the last step.
- **Check first.** One 20k-step run of plain TD3 on one map: the reward, the mask of applicable actions and the end of an episode agree
  with our environment on every step, and the time per step is measured. If a domain-run would take over 12 core-hours, stop and report.
- **Fewer steps than theirs**, stated in the paper: 100k and 300k in place of 800k and 1M.
