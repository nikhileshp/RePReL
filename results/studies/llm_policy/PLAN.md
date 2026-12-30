# Baseline: the LLM writes the policy itself

Asked by Nick, Dec 30, 21:53 UTC (card "Add a baseline where the LLM writes the policy itself?", answer "All seven
domains"). Written before any call.

**Question.** Do we need an abstraction and learned Q-values, or can the same LLM write the policy as code?
**Done before by:** Silver et al. 2024 (AAAI, arXiv 2305.11014: GPT-4 writes a Python program without search from the PDDL
domain and a few tasks, up to four rounds of error messages, larger test tasks); arXiv 2611.34656 (an LLM coding agent
reads the environment and writes the policy); Drexler et al. 2026 (arXiv 2612.08961: feedback with loops). This is an
adaptation, not their code: our environments have no PDDL model that a learner may use.

| | Ours | This baseline |
|---|---|---|
| Model, operators, runs | Haiku, 16 operators in seven domains, 5 runs | the same |
| Candidates | 3 rounds x 4 | the same: 240 calls (round 1 is new too) |
| Rules of the domain, facts, `dist` and `change` (distances "through"), no search | yes | the same words |
| The LLM writes | state and action features | `policy(s, P, actions)`: the actions to take, one is drawn at random |
| Q-values | learned from the sampled data | none, and none are shown |
| The refined abstraction in the prompt | shown | not shown (it was found with Q-values) |
| Feedback | unsafe abstract states with examples | share of training states from which the agent gets stuck in a loop, fails or gives up; reward per episode; up to the same number of examples; code of the best policy |
| Pick | success on the validation maps, safe candidates first | success on the same validation maps and starts, ties by the training maps |
| Test | whole task, zero-shot, the "fresh" maps | the same maps, starts, seeds and limit of steps |

Two points favor the baseline: it sees the code of its best policy (our prompt shows the features' names only), and its
feedback is about reaching the end, which predicts success better than pi* safety. Two points do not: it doesn't see the
refined abstraction, and errors at test time count as giving up.

**Main number:** success on the whole task, policy minus ours (feedback pi*), mean over the seven domains, 95% interval
from resampling runs and maps. Whatever comes out is reported. If the baseline is as good as ours, the paper has to say
what the abstraction adds (for example that it can keep learning on the new maps).

    bash results/studies/llm_policy/run.sh 4      # after no_feedback/run.sh has built the fresh maps
