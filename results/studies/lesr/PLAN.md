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
  is used here: within an episode, the largest change of the discounted return per change of the feature, averaged over
  episodes. Our features are often words and not numbers; two different words count as 1 apart.
- **Left out:** the intrinsic reward (all methods here share the same sampled data and Q-values), the raw state next to the
  features (it grows with the map), the separate call in which the LLM writes suggestions, and K = 6 (4 here, as ours).
- **Calls:** 16 operators x 5 runs x rounds 2 and 3 = 160 Haiku calls.
- **Main number:** whole task on the "fresh" maps, ours minus adapted LESR with the same pick rule (safe candidates first, then
  success on the validation maps), 95% interval over runs and maps. Second: LESR's pick without safety.

    bash results/studies/lesr/run.sh 4

## Original version

Their code and prompts with our environments behind their interface; to be specified here after reading their code. Its network
takes a state of fixed size, so it is trained and tested on the training map sizes and compared there with ours. It has no zero-shot
number for larger maps. No call and no training before this section is written.
