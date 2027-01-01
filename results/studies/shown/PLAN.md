# The LLM sees only the predicates of Initialize and Refine: MiniGrid

Written January 1, 2027, before the first call. Nick, 17:08 UTC: "Try for one domain"; 17:26 UTC, on the card "Which predicates should I
show the LLM in the one-domain test?": "Both sets, in MiniGrid" (45 calls).

**Why.** Today the prompt shows the full state, and Refine's result is only a hint next to it. Here the two steps decide what the LLM sees.

**What is shown.** The predicates that Initialize or Refine finds for the operator (`../refine_sets/RESULT.md`), each for every object.

| operator | shown | hidden |
|---|---|---|
| pickup | at, holding, facing | color, open, locked |
| unlock | at, holding, color, locked, facing | open |
| reach | at, facing, open | color, holding, locked |

As in the main runs the state also has the cells, the neighbors, the free cells and what is ahead (given by facing, the neighbors and at), and
the code may use the distance. So some hidden facts can still be inferred: a held key has no cell, and a closed door's cell is not free.

**One change.** The state format in the prompt, the state that the code gets and the states in the feedback have only these entries. Reading another one
is an error, and it goes back to the LLM as other errors do. The text of the rules, which mentions open, locked and colors, stays as it is. The model,
the three rounds of four candidates, the feedback, the distance "around", the training data, the maps and both pick rules are those of the main runs.

**Calls.** 3 operators, 5 runs, 3 rounds: at most 45 Haiku calls. The program stops at 45 saved replies.

**Comparison with the saved main runs** (no new calls for them), runs not paired:

1. Share of usable candidates (validation success at least .98; a candidate with an error is not usable), per round and over all rounds; mean over the
   three operators, 95% interval from resampling runs.
2. The picks under both rules on the final maps, whole task, normal step limit; 95% interval from resampling runs and maps. Main rule first.
3. How many candidates fail because they read a hidden entry.

**Decision rule.**

* *Worse*: the interval of 1 or of 2 (main rule) lies below 0. Then the LLM keeps the full state.
* *No sign of harm*: neither interval lies below 0, 1 is at least -.10 and 2 at least -.05. Then showing only these predicates is worth trying in the other
  domains, which needs Nick's yes.
* Otherwise: unclear.

**Limits, known before.** The saved runs reach 1.00 on the final maps, so 2 can only show harm. Five runs per operator show large differences only.
In the saved runs .95, .92 and .75 of the candidates of pickup, unlock and reach are usable. The sets were chosen after looking at what the
saved candidates of all domains read.

Run: `bash results/studies/shown/run.sh calls`, then `bash results/studies/shown/run.sh score 4`.
