# E0b: follow-up to E0 on the same toy domains

Sections 1 to 7 were written and committed **before** E0b was run and are not edited
afterwards. Results are added in section 8; changes after seeing data go in section 9.

## 1. Question

E0 left three defects. (a) The answer key missed parents that only change together.
(b) A profile with mixed outcomes was set aside, so a true parent of a summary target
(`others:count`) was detected less often as the log grew. (c) A blame could rest on a single
chance pair of rows. Do three changes remove them without breaking what held in E0?

## 2. Changes (one per defect; the E0 rule is run again beside the new one on the same logs)

- **A. Never set a group aside.** For each target: if any group has two rows that are equal in
  every lifted column and differ in outcome (mixed outcomes that no column explains), the
  target is checked with the independence test (as on Noisy) in place of the exact conflict
  rule. Otherwise the exact rule is used. The output names the rule used for each target.
  Under the test rule a column is blamed for the target when p < 0.05. Tested columns: every
  column that is not a parent of the target. Both test versions are reported; the thinned one
  is primary, as in E0.
- **B. Support of a blame.** Every blame carries the number of independent trajectory pairs
  that support it: pairs of rows from two different trajectories, one on each side of the
  blame, with every trajectory used in at most one pair. Pairs are chosen greedily, so the
  number is a lower bound of the largest possible one. A pair inside one trajectory counts 0.
  For a blame by the independence test, pairs are not defined; the number of distinct
  trajectories with rows in informative groups is reported in its place.
- **C. Extended answer key.** For columns that never change alone, the brute force also
  compares situations that differ in exactly two or three columns. Such a group is a parent
  of a target if the outcome differs and no column of the group is already a parent alone.
  Written to `e0b/truth/`; the E0 key stays as it was.

Two rule variants are run on every log: `E0` (set aside, exact blame, now with support) and
`E0b` (change A, with support). Both use the extended key.

## 3. Data

The same logs as E0: same domains, sizes (100 to 10,000), seeds 0 to 9 and generator seeds,
so every log is identical to its E0 log. Deterministic domains (switches, grabber_distinct,
grabber_shared): all candidates (true, one removed, one added), failure off and on. The
candidates whose parent sets changed with the extended key are marked. Noisy: only the
candidate with `locked(S)` removed (section 5).

## 4. Predictions and thresholds

**Q1.** With the missing pair added as parents, the Grabber conflicts on the next value of
`others:required` are no longer blamed on a column. Judged on grabber_distinct and
grabber_shared, `get`, candidate "`others:required` added", rule `E0b`. *Fails* on one blame
(exact, joint, or test with p < 0.05 thinned) on `next:others:required`.

**Q2.** Detection of `others:count` (`get`, failure on, removed) does not fall as n grows.
Detected in a run = blamed alone by the exact rule, or p < 0.05 (thinned) for it on some
target under the test rule. *Holds* if the rate at n = 10,000 is at least the rate at 1,000.
`others:count` is reported separately from the other removed parents, as "parent of a
summary target only", and stays in the list of failed E0 predictions.

**Q3.** Every wrong blame on Switches at n = 100 has exactly one supporting pair, and with a
minimum of two supporting pairs there are 0 wrong blames. Judged on the `E0` variant (the
rule that produced them), blames on summary targets with a summary column added. The same
counts are reported for the `E0b` variant.

**Q4.** Nothing that held in E0 changes under the `E0b` rule:
- P1a: true parents, own targets: 0 blames and 0 unexplained conflicts, every n and seed.
- P3 class A: `dusty(S)` added: 0 blames on any target.
- P4: every column constant in scope has coverage 0 and status `untested`.
- P5: grabber_shared `get`, true parents: reward and done show unexplained conflicts in every
  run at n = 10,000, and no column is blamed for reward or done.

## 5. The cause named in E0 and not tested there

On Noisy with `locked(S)` removed, the unthinned test rejected other columns in up to 28 of 60
tests. Named cause: those columns are related to `locked(S)` in the log.

Measure, per other masked column (`dusty(S)`, `others:required`, `others:count`) and n:
(i) rejections out of 20 (10 seeds, targets reward and done), both test versions;
(ii) association with `locked(S)`: Cramér's V over the rows of the log (mean over seeds), and
the share of seeds in which the independence test of the column against `locked(S)`, within
action groups, gives p < 0.05.

**Prediction.** The columns that reject most are the ones most associated with `locked(S)`.
*Holds* if, at n = 3,000 and at n = 10,000, the order of the three columns by unthinned
rejections equals their order by mean Cramér's V (ties in rejections count as agreeing).

## 6. Risks seen before running

- **Q3 is partly true by construction.** A 100-step log has 2 or 3 trajectories, so no blame
  there can have more than one independent pair. A minimum of two therefore also removes
  every *right* blame at n = 100. The cost is shown: the detection table of P2 is given with
  minimum support 1 and 2.
- **Q4, P5 may change.** Under the test rule, reward and done in grabber_shared are tested
  against `others:count`. Which item wins a tie depends on its index, and the count may carry
  information about that. A rejection would be a blame on reward or done and would fail P5.
- **Summary targets under the test rule.** With a correct candidate, about 5% of the tests can
  reject by chance; and on Switches `locked(S)` may be related to whether another switch is
  locked through the time in the episode. Blames on summary targets are counted and reported.
- **Sanity check.** The `E0` variant must give the same blamed columns per target as the E0
  instrument on the same log. The run stops with an error if it does not.

## 7. Fixed numbers

- N (compute limit per step) = 2 hours of wall time on this machine. E0b stops if it passes it.
- [B] for E1 = 100,000 logged steps (my choice, as asked; to be confirmed with the E1
  questions).
- 10 seeds; mean, bootstrap 95% interval, min to max where a mean is shown; 1000 permutations;
  level 0.05; coverage counts values with at least 5 rows.

Not part of E0b: the score, V*, Taxi, Office, the reachable-set statement (due before E1).
