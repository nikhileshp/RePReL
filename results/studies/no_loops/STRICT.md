# Only candidates without loops on the training maps reach validation and test

Nick, December 31, 2026, 03:41 UTC: "Only candidates that have no loops in training should be passed to test or to validation." Set after the
scores in TABLE.md were known. Distance "through", fresh maps, 5 runs. A run with an operator without a loop-free candidate counts as failed (0).
Scores are the saved ones (`python -m reprel.rddl.same_no_loops strict`). For "around", Nick chose to ask the LLM again (03:43 UTC, larger-maps thread).

| Domain | no feedback: complete runs | no feedback: whole task | pi*: complete runs | pi*: whole task | no loops: complete runs | no loops: whole task |
|---|---|---|---|---|---|---|
| goldminer | 0/5 | 0.000 | 0/5 | 0.000 | 0/5 | 0.000 |
| craftworld | 2/5 | 0.373 | 2/5 | 0.394 | 2/5 | 0.394 |
| minigrid | 0/5 | 0.000 | 0/5 | 0.000 | 0/5 | 0.000 |
| dungeon | 0/5 | 0.000 | 0/5 | 0.000 | 0/5 | 0.000 |
| office | 3/5 | 0.600 | 3/5 | 0.600 | 2/5 | 0.400 |
| taxi | 5/5 | 0.953 | 5/5 | 0.954 | 5/5 | 1.000 |
| boxworld | 0/5 | 0.000 | 0/5 | 0.000 | 0/5 | 0.000 |
| mean |  | 0.275 |  | 0.278 |  | 0.256 |
