# Superseded: 1g Taxi runs evaluated every 20,000 steps

The first 30 Taxi runs of 1g (2026-12-06, 21:40 to 22:01), moved here unchanged. They
evaluated every 20,000 steps, as 1a does, while 1b evaluates every 5,000: not the same
settings as 1b. The final evaluation then draws other episodes (the evaluation's random
generator has been used by a different number of earlier evaluations), so success differed
from 1b for the same kept set. Rerun with 5,000 steps between evaluations in the parent
folder. Switches and Grabber 1g runs were not affected (2,000 steps in every condition).
