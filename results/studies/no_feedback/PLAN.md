# Does the feedback help?

Written Dec 30, 2026, before any of the new LLM calls. Nick asked "Is the feedback what makes it work?" and chose
"All seven, 160 calls".

**What was known before.** In the saved runs, 4 candidates of round 3 are about as good as 4 of round 1 (best of 4
on the validation maps .95 and .92, unsafe training states 21% in both). The best of all 12 is better, but that mixes
the feedback with having more candidates. Taxi pickup in December, with coordinates in the prompt: safe
abstractions in 5 of 5 runs with feedback, 1 of 5 without, about the same success on new maps.

**Two sides**, version "through", 16 operators in 7 domains, 5 runs, 12 candidates per operator and run:

- *feedback*: the saved runs (`same_facts/proposals_v2`, Dungeon World `proposals_v3`). Rounds 2 and 3 show the
  earlier candidates, their scores and counterexamples of the best unsafe one.
- *none*: round 1 is copied from the saved run. Rounds 2 and 3 ask the prompt of round 1 again, word for word, with the
  same model. 16 x 5 x 2 = 160 Haiku calls, repeats included. The run stops at 160.

**Main measure.** Success on the whole task, zero-shot, on fresh larger maps: per operator the candidate with the highest
success on the validation maps, among the safe ones if there are any (the same rule for both sides). Mean over the maps,
5 seeds for ties, 5 runs, then the seven domains. A run in which an operator has no working candidate counts as 0.
Fresh maps: seeds 600 to 607 (Box World 30 to 35), drawn like the "new" sets. Taxi: the four 6x6 maps of
`taxi_new_maps`, which were drawn on Dec 24 and used there with other candidates, never with these.

**Feedback helps** if feedback minus none is at least +.05 and its 95% interval is above 0. The interval comes from
resampling runs within each domain, with the two sides of a run paired, since they share round 1. If the interval
includes 0, the text says that no gain was shown, not that there is none.

**Also reported:** the pick from round 1 alone (4 candidates); operator success on the validation maps and share of
unsafe training states, mean over the candidates of rounds 2 and 3; safe and crashed candidates.

**Limits, known before.** Five runs a side. The feedback side was asked one to two days earlier. Office and Taxi are at 1.00
already, so a gain cannot show there; the mean over all seven domains is therefore a cautious measure, and the table
gives every domain.

## Rounds 4 to 6 with feedback (Dec 30, before any of these calls)

Nick, 21:23 UTC: "Do more rounds and show". Every saved run goes on for three more rounds with the same feedback: 16
operators x 5 runs x 3 = at most 240 further Haiku calls, repeats included (`same_no_feedback more`). Rounds 1 to 3 are the
saved ones, and the rebuilt prompt of round 3 must equal the saved one.

**Shown for every round:** its 4 candidates (mean and best success on the validation maps, share of unsafe training
states), which compares rounds at an equal number of candidates; and the pick from all rounds so far on the whole task,
fresh larger maps, which mixes feedback with having more candidates. The first kind answers the question.
**More rounds help** if the mean success of round 6 minus round 3 is at least +.05 with an interval above 0.
