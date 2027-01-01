# Edit the best candidate, distance "around"

Written Jan 1, 2027, before any of the new LLM calls. Nick: "Run it" (16:18 UTC), on the offer of 40 calls for four operators.

**Question.** In rounds 2 and 3 our prompt shows the names of earlier features, their scores and up to three failures, but not their code.
Do the final picks get better if the LLM also sees the code of the best candidate and changes one thing?

**Sides**, rounds 2 and 3, 4 candidates each, the same round 1, Haiku, runs 0 to 4:

- *ours*: the saved runs of the main table. No new calls.
- *edit*: the same prompt, word for word, and then the code of the first candidate of its list (fewest training states without a shared
  optimal action; safe ones first) and "each of your 4 candidates is this candidate with exactly one change". The feedback stays about
  optimal actions. Every answer stays in, also one with more or no changes; the changes are counted. Unlike the test in Box World
  (`edit_best`), nothing is rejected for an old counterexample, so both sides have twelve candidates and the same pick rule.

**Operators:** Gold Miner `reach` and `mine`, MiniGrid `reach`, Dungeon World `get_key_in_door`. They were chosen because our final pick often
comes from a later round there, so the result says nothing about the other operators.

**Calls.** 4 operators, 5 runs, 2 rounds: 40. An unusable answer counts and is not asked again. If a round is missing, the domain is
reported as not complete and Nick is asked before any further call.

**Main measure.** Success on the whole task, with the picks of the four operators from *edit* and all other operators as in the main table, on
the first larger maps (the sets "new", 8 maps per size). They are neither the validation maps nor the final maps, so the final maps are not used to choose the
method. They were used in tests before December 30, but not for these picks.
Pick rule: no loop from the plans' starts, then validation, then fewest abstract states. The same table under "validation only" is reported next to it (Nick
may drop the loop check; asked at 16:22 UTC).

**Edit replaces our feedback only if** edit minus ours is at least +.05 (mean of the three domains) with a 95% interval above 0 (runs and maps resampled) under the
pick rule that is then the main one. Otherwise the method stays as it is.

**Known before the calls:** MiniGrid is at 1.00 on the final maps and Dungeon World at .90, so nearly all of the possible gain is in Gold Miner (.46).

**Second measure** (added Jan 1, 16:35 UTC, still before any call): the share of usable candidates in rounds 2 and 3, that is, at least .98
success on the validation maps, before any pick. In the saved "around" runs it is .76 without feedback and .84 with ours (16 operators; "through" .59 and .55), seen
before this was written. It doesn't decide whether edit replaces our feedback; it says whether the LLM's answers get better.

**Also reported:** candidates without loops, mean validation success of rounds 2 and 3, abstract states and round of the picks, number of changed features.

**Nick's prediction** (16:42 UTC, before any call): with "around", edit has more effect than the regular counterexample feedback. In the saved "around" runs of
these four operators the regular feedback changes 3 to 9 features per candidate compared with the best one so far.
