# "No loops" as feedback and as test, seven domains

Whole task, zero-shot, fresh larger maps, mean of 5 runs. Column names: which feedback the LLM got, and which test comes before the validation maps in
the pick. Rules of PLAN.md: better if the gain is at least .05 with an interval above 0; as good if the interval is above -.05.

- **Feedback, same pick rule (FINAL_TEST.md, the main rule since Dec 30, 22:45 UTC, before any score): no loops minus pi* -.006 [-.042, +.022]: as good,
  not better.** No loops minus no feedback: +.022 [-.025, +.071].
- **The pair named first in PLAN.md** (feedback and test both relaxed, minus both pi*): -.015 [-.057, +.018]: nothing is claimed.
- **Test:** putting candidates that pass the no loops test first does not help: -.013 [-.033, +.001] (feedback pi*).

| Domain | feedback pi*, test none | feedback none, test none | feedback no loops, test none | feedback pi*, test pi* | feedback none, test pi* | feedback no loops, test pi* | feedback pi*, test no loops | feedback none, test no loops | feedback no loops, test no loops |
|---|---|---|---|---|---|---|---|---|---|
| goldminer | 0.962 | 0.920 | 1.000 | 0.962 | 0.920 | 1.000 | 0.896 | 0.920 | 0.934 |
| craftworld | 0.978 | 0.976 | 0.985 | 0.978 | 0.976 | 0.985 | 0.983 | 0.964 | 0.985 |
| minigrid | 0.918 | 0.918 | 0.919 | 0.918 | 0.918 | 0.919 | 0.890 | 0.918 | 0.919 |
| dungeon | 0.844 | 0.829 | 0.734 | 0.844 | 0.829 | 0.734 | 0.844 | 0.774 | 0.734 |
| office | 0.974 | 0.974 | 0.962 | 0.974 | 0.974 | 0.962 | 0.974 | 0.974 | 0.962 |
| taxi | 0.954 | 0.953 | 1.000 | 0.954 | 0.953 | 1.000 | 0.954 | 0.953 | 1.000 |
| boxworld | 0.941 | 0.806 | 0.931 | 0.941 | 0.806 | 0.931 | 0.941 | 0.806 | 0.931 |
| mean | 0.939 | 0.911 | 0.933 | 0.939 | 0.911 | 0.933 | 0.926 | 0.901 | 0.924 |
loops minus feedback: -0.006 [-0.042, +0.022]
loops minus none: +0.022 [-0.025, +0.071]
feedback minus none: +0.028 [-0.003, +0.064]
loops+ minus feedback*: -0.015 [-0.057, +0.018]
feedback+ minus feedback*: -0.013 [-0.033, +0.001]
feedback+ minus feedback: -0.013 [-0.033, +0.001]
feedback* minus feedback: +0.000 [+0.000, +0.000]

## Second measure: within twice the planner's steps

loops minus feedback: +0.003 [-0.032, +0.032]
loops minus none: +0.022 [-0.025, +0.068]
feedback minus none: +0.018 [-0.011, +0.053]
loops+ minus feedback*: -0.022 [-0.077, +0.023]
feedback+ minus feedback*: -0.034 [-0.084, +0.001]
feedback+ minus feedback: -0.034 [-0.084, +0.001]
feedback* minus feedback: +0.000 [+0.000, +0.000]
