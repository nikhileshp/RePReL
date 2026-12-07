# Old scoring: the gpt-oss 1b checkpoint runs (2026-12-06)

1b, Taxi with 1 passenger, seeds 3000 and 3001 (generations 0 and 1), run at 17:16 with
the earlier ranking of candidates (open abstract-state-action pairs, then kept variables,
then edges; their records name no `scoring`). The ranking was replaced afterwards
(`results/dynabs/exp1/README.md`, section 1.1) and both runs were rerun under the new
scoring into `../runs/`. These files were moved here unchanged, with their console
output, their run logs and (not in git) their stored rows in `raw/`. The analysis of the
model folder reads `../runs/` only, so these runs are not in its tables.
