# Distance through obstacles or around them

**Correction, Dec 28:** this table does not use the distance as D2L does. For fire and detonate it
says whether the cell they point at is closer to the target. D2L sees only whether the action
changes the distance from the agent, and firing does not move the agent. With exactly D2L's use
(`d2l_style.py`), CraftWorld is the same (.88 / .92 and 1.00 / 1.00), but Gold Miner falls to
.06 / .01 (through) and .04 / .01 (around).

One distance from the agent to the operator's object: is it zero, and does an action lead to or
point at a closer cell. No LLM. `compare.py` learns values from the training data and runs the whole task
on the larger maps (100 starts, 5 seeds, zero-shot). Trees and rocks are obstacles. "Around" uses
only cells that can be entered now.

| Zero-shot success | Through obstacles | Around them |
|---|---|---|
| CraftWorld 8x8 / 10x10 | .88 / .92 | 1.00 / 1.00 |
| Gold Miner 6x6 / 8x8 | .62 / .50 | .42 / .16 |

Share of training states whose abstract state has no shared optimal action:

| Operator | Through | Around |
|---|---|---|
| CraftWorld pick | .094 | .010 |
| CraftWorld go_to | .049 | 0 |
| Gold Miner get | .096 | .019 |
| Gold Miner reach | .332 | .689 |
| Gold Miner mine | .566 | .503 |

In Gold Miner the gold lies behind rock, so the distance around obstacles is infinite until the
agent has dug through and gives no direction.

Adding the contents of all four neighbor cells and the held object makes training safer in most
operators but creates abstract states that never occur in training: zero-shot falls to 0 to .57.
Files: `craftworld_zero.json`, `goldminer_zero.json` (`+cells` = with neighbor cells).

These rules were written by hand; they show what a distance gives away, not how the LLM, D2L or
GRL would score with it.
