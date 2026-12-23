# CraftWorld DQN, all-types abstraction, eps floor 0.3, 2M steps (Sun Dec 20 09:44:02 PM CST 2026)

Driver log: done

| condition | s0 last5 / peak@step | s1 last5 / peak@step | s2 last5 / peak@step | s3 last5 / peak@step | s4 last5 / peak@step | mean last5 | mean peak |
|---|---|---|---|---|---|---|---|
| forge | 0.80 / 1.00@800k | 0.70 / 0.95@320k | 0.01 / 0.05@240k | 0.70 / 1.00@1060k | 0.83 / 0.95@400k | 0.61 | 0.79 |
| expert | 0.07 / 0.25@1280k | 0.77 / 0.95@860k | 0.17 / 0.50@1760k | 0.01 / 0.15@1300k | 0.71 / 0.95@1420k | 0.35 | 0.56 |
| none | 0.76 / 0.90@1380k | 0.73 / 0.95@1140k | 0.76 / 0.95@1920k | 0.29 / 0.65@480k | 0.65 / 0.95@1880k | 0.64 | 0.88 |
| refine50k | 0.54 / 0.70@800k | 0.57 / 0.85@1620k | 0.69 / 0.85@1620k | 0.33 / 0.65@1781k | 0.36 / 0.60@1801k | 0.50 | 0.73 |
| refinedrop | 0.01 / 0.10@120k | 0.01 / 0.10@1081k | 0.04 / 0.10@80k | 0.01 / 0.10@220k | 0.03 / 0.05@160k | 0.02 | 0.09 |

Finished runs (curves.json): 25 / 25
Leftover checkpoints: 

Logs with Traceback:
none
FORGE            seeds 5  up to 2.00M  last-5 mean 0.61
Expert-written   seeds 5  up to 2.00M  last-5 mean 0.35
No abstraction   seeds 5  up to 2.00M  last-5 mean 0.64
Refine+Drop      seeds 5  up to 2.00M  last-5 mean 0.02
Refine only      seeds 5  up to 2.00M  last-5 mean 0.50
plot: /home/nick/cw_alltypes_rl/q3_craftworld_alltypes.png
