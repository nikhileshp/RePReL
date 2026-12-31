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

**Written with the adapter, before any call (Dec 30, 23:00 UTC).** Code: `lesr_env.py`, `lesr_original.py`, tests `test_lesr_env.py`.
Where the plan left a choice, the one that favors LESR:

- **State:** rows and columns of the agent and of the things that exist once, flags for what is held, and one 0/1 entry per kind and
  cell of the largest training map (Gold Miner 45 entries, CraftWorld 227). Coordinates make distances easy to write.
- **Actions:** one score per direction and kind of action (Gold Miner 16, CraftWorld 6), which is one per ground action that can apply
  to the agent's cell, so the network does not have to learn it again for every cell.
- **Training maps:** all 14 of Gold Miner; of CraftWorld's 39 those with sticks, because the whole task does not exist on the others.
- **Checks of an answer:** on 1,500 states of the environment, not on one random vector, so that no training breaks later. A bad answer
  is asked again (at most 12 answers per round). Only numpy may be imported.
- **Their files are unchanged.** `lesr_main.py` gives the prompts and `lesr_train.py` trains (one process each, no tmux). Haiku gets
  their chat as one text and has no temperature setting. Their final networks are trained with the same command.
- **Kept from theirs:** 25,000 random steps before the training starts, so a candidate with 100k steps learns for 75k.
- **Check, 20k steps of plain TD3** (training from step 5,000, for this check only): every step, reward, applicable action and end
  agrees with our environment (tests); 8.9 ms per step in Gold Miner and 12.6 in CraftWorld on the loaded PC, so 6.7 and 9.4
  core-hours per run. The reward at the end was -30.0 and -28.4 per episode, that is, almost no episode was finished.

**Order, changed before any call or training run of the original (Dec 30, 22:54 UTC).** Because the check ended near the lowest reward:

1. Plain TD3 first: 3 seeds x 300k steps per domain, no call. Share of finished episodes and reward per episode on all training maps
   (at most 3 starts each, spread evenly) after 100k, 200k and 300k steps (`original/plain/`). `lesr_keep.py` keeps the network of every 100k steps; their
   training code is unchanged.
2. Then one run of LESR per domain (2 x 21 calls), with its three final networks.
3. Per domain, over the 18 candidates of that first run: if none finishes more than 5% of the episodes on the training maps, the domain
   stops there and is reported, because the rewards then tell the LLM nothing and more runs would only repeat it. Otherwise runs
   2 and 3 follow. The LLM is not told the share of finished episodes; it gets what LESR gives it.
4. The numbers of the first runs are reported in any case.
5. Three of CraftWorld's 681 training starts are left out for LESR, because the task cannot be solved from them (in one the agent is
   walled in and no action applies, which would have stopped the training).

**Random actions and a noise column (Dec 31, 02:14 UTC). Added after seeing the plain TD3 control and before any LESR run or call.**
Reason: plain TD3 is below random actions on the training maps. After 300k steps it finishes 0 of the episodes in Gold Miner and .19 in
CraftWorld (mean of 3 seeds), random applicable actions .40 and .30.

- The deterministic network stays the main number, as in LESR's own evaluation.
- Random applicable actions stand next to it in every LESR table.
- The final networks of plain TD3 and LESR are also scored with LESR's own exploration noise, on the same maps and starts, mean of 5
  draws of the noise: normal, standard deviation 0.1 of the largest action, cut to [-1, 1] (`--expl_noise`, `lesr_train.py` line 94, used
  in lines 217 to 220, commit 5ebab422).
- The 5% rule for runs 2 and 3 stays. In CraftWorld plain TD3 already passes it in 2 of 3 seeds after 300k steps.

**Why plain TD3 is below random actions** (`lesr_original cycles`, final networks, training maps, `original/plain/cycles_*.json`): all 102
unfinished episodes in Gold Miner and all 241 in CraftWorld come back to an earlier state and then repeat a cycle, with a median length of 2
steps, until step 300. With the noise plain TD3 finishes .02, .15 and .02 in Gold Miner and .40, .02 and .60 in CraftWorld (3 seeds).

**Repair of the check of the answers (Dec 31, 05:45 UTC). No network had been trained and no score existed.** The first runs stopped in round 0:
of 12 answers each, the check took 1 in Gold Miner and 0 in CraftWorld, although every one holds valid Python. It refused names with a leading
underscore (`_BIG`) and `heapq`, `collections`, `itertools`, `math`; and LESR's way of cutting the code out (up to the last "return") took
prose behind the code along. Now the code block itself is taken, these four modules and names with one underscore are allowed. File access, other
imports, attributes with an underscore, names with two and Python's internals stay blocked. The 24 saved answers are used again in
their order. Only run 0 of each domain goes on; runs 2 and 3 wait for a decision.

**Second change of the check, after the start (Dec 31, 07:34 UTC).** The scores of round 0 existed in both domains; no answer that had been accepted
changed. Gold Miner had stopped in round 1: 10 of 12 answers import `functools.lru_cache`. The original LESR does not restrict imports, so the check
should refuse only what is unsafe to run. New, only as `from ... import ...`: `lru_cache`, `cache`, `reduce`, `partial` of functools;
`bisect`, `bisect_left`, `bisect_right`, `insort`; the public names of typing without an underscore (typing also holds `sys`, which stays blocked). Whole
modules, `warnings`, `sys`, `os` and names with two underscores stay blocked. The saved answers of round 1 are checked again in their order,
without new calls; the one that imports `warnings` stays refused.
