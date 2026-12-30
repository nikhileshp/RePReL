# One learning rate for few-shot: plan

Written December 30, 2026, before any run of this study. No LLM call. Reason: in `same_facts`,
few-shot is often below zero-shot, and success jumps between checkpoints (`exploratory/`).

## Settings

The update is Q(x, b) <- Q(x, b) + a * (target - Q(x, b)) for an abstract state x and action b.

1. `0.1`: a = 0.1, as now
2. `0.01`: a = 0.01
3. `shrink`: a = 0.1 / (1 + n / 50), n = number of updates of this pair (x, b), this one included

Everything else stays: exploration 0.1, discount 0.99, 50,000 steps, success every 5,000 steps,
start from the training values, "through", learning in the abstract table.

## Choice

ONE setting for all seven domains and for both methods: LLM (rule so far, 5 runs) and D2L greedy
(size 8), 3 seeds (0 to 2). LLM candidates: `proposals_v2`, Dungeon World `proposals_v3`.

**Measure:** success on the whole task, mean over the ten checkpoints after step 0. Mean over maps,
seeds and runs within a domain and method, then over the 14 pairs of domain and method. The highest
mean wins; if two are within .005, the one with the higher worst domain-method pair.

**Maps, none of them a test map of the final comparison:**

| Domain | Maps for the choice |
|---|---|
| MiniGrid | held-out validation maps "10x10 few" (branch claude/project-thread-u6f9u9) |
| Box World | held-out validation maps "eight few" (same branch) |
| CraftWorld, Gold Miner, Dungeon World, Office, Taxi | training maps |

The validation maps of the last five domains are among the usual test maps, so they are not used.
On training maps the agent starts from values that were learned on the same maps. That can show
whether a setting damages good values, but hardly whether it learns something new. This may favor
small rates, and is a limit of the choice.

## Test, after the choice

Usual test maps of `same_facts`, all seven domains, LLM (5 runs) and D2L greedy, 5 seeds each:
the chosen setting and 0.1, each with transfer and from scratch, whole curves saved.

- **From scratch:** the same abstraction and setting; every value starts at 0.
- Curves for 0.1 with transfer exist already (`score_proposals_v2`, `score_proposals_v3`) and are
  taken from there after a check that rerunning some of them gives the same numbers.
- If 0.1 is chosen, only the from-scratch runs are new.

Reported per domain and method: zero-shot, last point, mean over the ten checkpoints, from scratch.
No setting is changed after a test score is seen. `exploratory/` was run on test maps (Office,
CraftWorld, MiniGrid) before this plan and suggested the third setting; it is not evidence.
