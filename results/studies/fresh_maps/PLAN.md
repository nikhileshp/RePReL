# Zero-shot on many more new maps: plan

Written December 30, 2026, before any score on these maps. Nick, 21:37Z: "We need a lot more test
instances right?" The final test of `learning_rate` had few maps per size, so its numbers say little
about other maps. No LLM call, nothing is learned or picked again.

- **Maps:** `same_no_feedback.TESTS` at 155c42ab ("... fresh"): 32 maps per size with up to 3 starts in
  MiniGrid, CraftWorld, Gold Miner, Dungeon World and Office, the same sizes as the "new" maps. Box World
  (8 maps in each of three sets) and Taxi (12 maps) follow when their models are built.
- **Abstractions:** the picks fixed in `learning_rate/picks`. LLM, 5 runs: validation pick (`held`, main
  row) and rule so far (`now`). D2L with optimal steps only: validation pick (`d2l-held`, main row) and
  greedy size 8 (`d2l`). D2L with slack later, its picks are not final.
- **Score:** zero-shot, whole task, 5 seeds for ties, per map, within the normal step limit (300 steps)
  and within twice the plan's steps. The normal limit is the main measure.
- **Reported:** per domain the mean over sizes; the mean over domains; 95% intervals that resample the
  maps of every size and the LLM's runs together (`same_no_feedback.both`; D2L has one run, so only its
  maps). Differences: LLM minus D2L, and validation pick minus rule so far, on the same maps.
  All numbers are reported, also where they are lower than on the "new" maps.
- **Check first:** the same code must give the saved zero-shot scores of the "new" maps exactly.
