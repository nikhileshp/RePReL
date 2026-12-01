# E0b: follow-up to E0 on the same toy domains

Sections 1 to 8 were written and committed **before** E0b was run and are not edited
afterwards. Results are added in section 9; changes after seeing data go in section 10.

Revision note: a first version of this file (commit `a02562f`) had the thinned test as
primary. It was replaced, before any E0b run, after the instructions on thinning arrived. The
only E0b output that existed at that time was the extended answer key (`truth/`).

## 1. Question

E0 left three defects. (a) The answer key missed parents that only change together.
(b) A profile with mixed outcomes was set aside, so a true parent of a summary target
(`others:count`) was detected less often as the log grew. (c) A blame could rest on a single
chance pair of rows. Do the changes below remove them without breaking what held in E0? And
is the test without thinning sound and more powerful than the thinned one?

## 2. Changes

- **A. Never set a group aside.** For each target: if any group has two rows that are equal in
  every lifted column and differ in outcome, the target is checked with the independence test
  in place of the exact conflict rule. Otherwise the exact rule is used. The output names the
  rule used for each target. On Noisy every target uses the test.
- **B. Support of a blame (exact rule).** Every blame carries the number of independent
  trajectory pairs that support it: pairs of rows from two different trajectories, one on
  each side of the blame, every trajectory used in at most one pair. Pairs are chosen
  greedily, so the number is a lower bound of the largest possible one. A pair inside one
  trajectory counts 0.
- **C. Extended answer key.** For columns that never change alone, the brute force also
  compares situations that differ in exactly two or three columns. Such a group is a parent
  of a target if the outcome differs and no column of the group is a parent alone. Written to
  `e0b/truth/`. Found in scope: one group, `others:count & others:required`, parent of the
  next value of `others:required` for `get` (both Grabber variants, failure off and on). The
  single-column parents are identical to the E0 key.

## 3. The three tests

All test "the column tells nothing about the target's outcome, given the target's parents and
the action", with the G statistic summed over groups, 1000 permutations inside groups, level
0.05.

- **Primary: all rows, no thinning.** Reason given: if the kept parents are sufficient, the
  outcome at each step depends only on the parents and the action, so the rows of a group are
  independent even inside one trajectory.
- **Secondary (comparison in E0b only): thinned.** One random row per trajectory per group.
- **Fallback (built now, used later only if the primary fails its prediction): one record per
  trajectory per group.** The record holds, for each outcome value, the share of that
  trajectory's rows in the group with that outcome. If the column takes several values inside
  the trajectory, the trajectory is split by value into one record per value. Statistic: sum
  over groups and column values of (number of records) x (squared distance between the mean
  share vector of the value and the mean share vector of the group). P-value: the column's
  values are permuted among the records of each group. Records of one split trajectory are
  treated as separate records; this is an approximation. Reported beside the other two.

**Random draws.** Every test is run with 5 independent draws (thinning and permutations).
Rates are given as the mean over draws with min to max. A column *rejects* when the median of
its 5 p-values is below 0.05.

**Blame under the test rule is done by a loop, not by a corrected test.** Round 0 tests every
column that is not a parent of the target. If some reject (primary test), the one with the
strongest dependence is added as a parent of the target and the others are tested again; this
repeats for at most 3 additions. Strength = estimated conditional mutual information,
G / (2 x rows). The output lists the columns added, in order, and which other columns stop
rejecting after each addition. The columns added are the columns *blamed by the loop*. Rounds
after round 0 use the primary test only.

## 4. Data and candidates

The same logs as E0: same domains, sizes (100 to 10,000), seeds and generator seeds, so every
log is identical to its E0 log.

- Deterministic domains (switches, grabber_distinct, grabber_shared), seeds 0 to 9, failure
  off and on: the true parents, every true parent removed, and the added candidates of class A
  (`dusty(S)`) and class C (summary columns). Class B (a constant column added) is not rerun:
  adding a constant column changes no group. P4 is judged on the candidates that are run.
  Candidates whose parent sets changed with the extended key are marked. Two rule variants
  per log: `E0` (set aside, exact blame, with support) and `E0b` (change A).
- Noisy: true parents with seeds 0 to 199 (Q5); `locked(S)` removed with seeds 0 to 9 (Q6,
  the loop, the association and the E0 gap).

`others:count` (`get`, failure on) is reported separately from the other removed parents, as
"parent of a summary target only". It stays in the list of failed E0 predictions.

## 5. Predictions and thresholds

**Q1.** With the missing pair added as parents, the Grabber conflicts on the next value of
`others:required` are no longer blamed on a column. Judged on both Grabber variants, `get`,
candidate "`others:required` added", rule `E0b`. *Fails* on one exact blame (alone or joint)
or one column blamed by the loop for `next:others:required`.

**Q2.** Detection of `others:count` (`get`, failure on, removed) does not fall as n grows.
Detected in a run = blamed alone by the exact rule, or blamed by the loop, on some target.
*Holds* if the rate at n = 10,000 is at least the rate at 1,000.

**Q3.** Every wrong blame on Switches at n = 100 has exactly one supporting pair, and with a
minimum of two there are 0 wrong blames. Judged on the `E0` variant (the rule that produced
them): blames on summary targets with a summary column added. The `E0b` variant is reported
beside it.

**Q4.** Nothing that held in E0 changes under the `E0b` rule:
- P1a: true parents, own targets: 0 exact blames, 0 unexplained conflicts, every n and seed.
- P3 class A: `dusty(S)` added: 0 blames on any target.
- P4: every column constant in scope has coverage 0 and status `untested`.
- P5: grabber_shared `get`, true parents: reward and done show unexplained conflicts in every
  run at n = 10,000, and no column is blamed for reward or done (exact or by the loop).

**Q5.** With the true parents, the primary test's false-alarm rate on Noisy is at or below 5%
at every n (200 seeds, own targets, each failure setting, each of the 5 draws). Judged as P1
in E0: *fails* if, for some n and draw, the exact 95% binomial interval of the rate lies
wholly above 0.05. If it fails: stop and report; it would mean a hidden factor persists
across steps. The thinned and fallback rates are reported beside it.

**Q6.** On Noisy at n = 100 with `locked(S)` removed, the primary test detects the removed
parent in more runs than the thinned test did in E0 (0 of 10), and so does the fallback.
Detected = the column rejects on reward or on done. *Holds* for a test if it detects in at
least 1 of 10 runs.

**Cause named in E0 (other columns rejecting once `locked(S)` is removed).** Per other
masked column (`dusty(S)`, `others:required`, `others:count`) and n: rejections out of 20
(10 seeds, reward and done) for each test; association with `locked(S)`: Cramér's V over the
rows of the log (mean over seeds) and the share of seeds in which the primary test of the
column against `locked(S)`, within action groups, rejects. *Prediction:* the columns that
reject most are the ones most associated with `locked(S)`. *Holds* if, at n = 3,000 and
n = 10,000, the order of the three columns by primary rejections equals their order by mean
Cramér's V (ties in rejections count as agreeing). The loop gives a second reading: after
`locked(S)` is added, which of these columns stop rejecting.

**Gap in the E0 report.** Detection of the removed parent on Noisy without thinning at
n = 300, 1,000, 3,000 and 10,000 is tabulated with the other two tests. (E0, failure off:
10 of 10 at each of these n; it was in `tables.md` and missing from the report.)

## 6. Risks seen before running

- **Q3 is partly true by construction.** A 100-step log has 2 or 3 trajectories, so no blame
  there can have more than one independent pair. A minimum of two also removes every *right*
  blame at n = 100. The P2 detection table is given with minimum support 1 and 2.
- **Q4, P5 may change.** Reward and done in grabber_shared now go to the test rule. Which item
  wins a tie depends on its index, and `others:count` may carry information about that. If the
  loop adds it, P5 fails.
- **Summary targets under the test.** With a correct candidate about 5% of tests reject by
  chance. On Switches, `locked(S)` may be related to whether another switch is locked through
  the time in the episode. Loop blames on summary targets are counted and reported.
- **Q5.** The primary treats rows of one trajectory as independent. E0's rates without
  thinning were 0.010 to 0.049 with one draw, so I expect Q5 to hold.
- **Sanity check.** The `E0` variant must give the same blamed columns per target as the E0
  instrument on the same log. The run stops with an error if it does not.

## 7. Fixed numbers

- N (compute limit) = 2 hours of wall time on this machine; E0b stops if it passes it.
- [B] for E1 = 100,000 logged steps (my choice, as asked; to be confirmed with the E1
  questions).
- 10 seeds (200 for Q5); 5 draws per test; 1000 permutations; level 0.05; coverage counts
  values with at least 5 rows; at most 3 loop additions per target.
- Mean, bootstrap 95% interval and min to max where a mean over seeds is shown.

## 8. Not part of E0b

The score, V*, Taxi, Office, the reachable-set statement (due before E1), a decision on which
test to use later (taken at the stochastic Taxi experiment, from its negative control).

---

## 9. Results (added after the run; sections 1 to 8 above are unchanged)

Run: `uv run python scripts/data_driven_e0b.py --out results/data_driven/e0b --workers 11
--seeds 10 --noisy-seeds 200 --hours 2.0`; 1,150 logs; wall time 2,317 s; not stopped by the
time limit. The run was started at commit `8f52b96`. `meta.json` says `2120ecc`, because the
hash is read when the run ends and the summariser was committed in between; that commit does
not touch the run script or the library. Tables: `tables.md`. Example: `examples.json`.
The check "the E0 variant blames what the E0 instrument blames" held on every log.

Raw records (`raw/`, ignored in git; seeds 0 to 9, Noisy true parents 0 to 199), sha256:

    00f54535325a27bb09cb64cf5d831c4de1ffddadce53171af10a85c4c967c3b9  raw/grabber_distinct.json
    a53fb482a94e1ba1511c7cd72b53b455e227323abfc6118920510154a26b7e9e  raw/grabber_shared.json
    814c34296d8cd7c121f9438435f4d916c2103c0869c45b032501cc947233996a  raw/noisy.json
    2aa4338106350c0fb64f2e1a0bbb3d212858b93106e847063b7b83197fa54983  raw/switches.json

| Prediction | Result | Number |
|---|---|---|
| Q1 | held | 0 blames on `next:others:required` in 200 checks; the target is a function of its parents in every log (0 unexplained conflicts) |
| Q2 | held | `others:count` detected in 2, 5, 10, 10, 10 of 10 runs (E0 rule on the same logs: 2, 7, 10, 8, 6) |
| Q3 | held | the 6 wrong blames at n = 100 have 1 supporting pair each; with a minimum of two: 0 |
| Q4, P1a | held | 0 blames and 0 unexplained conflicts on own targets in 300 checks |
| Q4, P3 class A | held | 0 blames in 100 checks |
| Q4, P4 | held | coverage 0 and `untested` for every constant column |
| Q4, P5 | held | unexplained conflicts in 10 of 10 runs from n = 1,000; 0 exact blames, 0 loop blames |
| Q5 | held | primary false-alarm rate 0.011 to 0.048 (mean over draws); no draw has its interval above 0.05 |
| Q6, primary | held | 7 of 10 at n = 100 (thinned: 0 of 10) |
| Q6, fallback | **failed** | 0 of 10 at n = 100 |
| Cause, by order of Cramér's V | **failed at n = 3,000**, held at n = 10,000 | n = 3,000: `others:required` rejects 24 of 40 with V 0.082, `others:count` 20 of 40 with V 0.104 |

### Things the predictions did not ask for but the tables show

- **The fallback test is not sound as built.** With the true parents on Noisy its
  false-alarm rate rises with n: 0.009, 0.053, 0.114, 0.152, 0.253. Not investigated.
- **Change A moves the wrong blames on Switches instead of removing them.** With a summary
  column added, the E0b rule gives 0 exact blames on summary targets, but the loop blames
  `locked(S)` in 48 to 74 of 100 checks per target and `dusty(S)` in 12 to 16 of 100, at
  every n (240 loop blames in all). Round 0 on these targets: `locked(S)` rejects in 46 of 60
  tests at n = 10,000 with the primary test, 28 of 60 thinned, 47 of 60 fallback; `dusty(S)`
  10 of 60 primary, 0 of 60 thinned. On Grabber summary targets the loop blames nothing.
- **Change A costs detection at small n for two own parents.** `get`, failure on, n = 100:
  `at(X,Pos)` 10 of 10 with the E0 rule, 7 of 10 with the E0b rule; `at(hand,Pos)` 10 and 9.
  From n = 1,000 all are 10 of 10.
- **Support.** Requiring one pair from different trajectories already drops some E0
  detections at n = 100 (`at(hand,Pos)`, `get`, failure off: 8 to 5 of 10): those blames
  rested on rows of one trajectory. Requiring two gives 0 or 1 of 10 at n = 100 for every
  parent, and 10 of 10 from n = 1,000.
- **The loop on Noisy.** It adds `locked(S)` first in 28 of 40 target-runs at n = 100 and in
  40 of 40 from n = 300. Of 137 primary rejections of other columns, 129 stop after
  `locked(S)` is added and 8 remain.
- **Thinned test.** False-alarm rate 0.000 to 0.055; detection of `locked(S)` 0 of 10 at
  n = 100 and 300, 10 of 10 from n = 1,000.

### Not checked

- Why the fallback test over-rejects, and why `locked(S)` and `dusty(S)` reject on the
  Switches summary targets (a real link through the time in the episode, or rows of one
  trajectory not being independent when the parents are not sufficient).
- Whether a rerun gives the same raw bytes.
- The score, V*, Taxi, Office; logs above 10,000 steps.
- Q2, Q6 and the cause rest on 10 seeds.
- The support number is a greedy lower bound, not the largest matching.

## 10. Changes to thresholds or measures after seeing data

- The first table build counted a removed parent as detected by the "E0 rule" only when the
  blame had at least one supporting pair. That did not reproduce E0. The row was relabelled
  and a row "any support" added for both rules. Q2 was written with no minimum support and is
  judged that way; with a minimum of one its numbers are the same.
- No threshold was changed.
