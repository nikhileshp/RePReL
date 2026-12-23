# CDL vs grounded TRIM, taxi, 2 passengers, seed 1, CMI threshold 0.02, 30000 gradient steps

| ground operator | train rows | method | kept | held-out conflict rate | s |
|---|---|---|---|---|---|
| drop(p1) | 1000 | grounded TRIM (empty start) | none | 0.1640 | 0 |
| drop(p1) | 1000 | grounded TRIM (pddl start) | none | 0.1640 | 0 |
| drop(p1) | 1000 | CDL + Unroll(R, beta) | at(p2,X1), delivered(p1), delivered(p2), dest(p1,X1), in(p1,X1), in(p2,X1) | 0.0708 | 2261 |
| drop(p1) | 1000 | CDL own abstraction | none | 0.1640 | 0 |
| drop(p1) | 1000 | full ground state | at(p1,X1), at(p2,X1), at(taxi,X1), delivered(p1), delivered(p2), dest(p1,X1), dest(p2,X1), in(p1,X1), in(p2,X1) | 0.0000 | 0 |
| drop(p1) | 3000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0082 | 1 |
| drop(p1) | 3000 | grounded TRIM (pddl start) | at(taxi,X1), dest(p1,X1) | 0.0000 | 1 |
| drop(p1) | 3000 | CDL + Unroll(R, beta) | delivered(p1), dest(p1,X1), in(p1,X1), in(p2,X1) | 0.1640 | 2103 |
| drop(p1) | 3000 | CDL own abstraction | none | 0.1640 | 0 |
| drop(p1) | 3000 | full ground state | at(p1,X1), at(p2,X1), at(taxi,X1), delivered(p1), delivered(p2), dest(p1,X1), dest(p2,X1), in(p1,X1), in(p2,X1) | 0.0000 | 0 |
| drop(p1) | 10000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0082 | 3 |
| drop(p1) | 10000 | grounded TRIM (pddl start) | at(taxi,X1), dest(p1,X1) | 0.0000 | 3 |
| drop(p1) | 10000 | CDL + Unroll(R, beta) | in(p1,X1), in(p2,X1) | 0.1640 | 2185 |
| drop(p1) | 10000 | CDL own abstraction | none | 0.1640 | 0 |
| drop(p1) | 10000 | full ground state | at(p1,X1), at(p2,X1), at(taxi,X1), delivered(p1), delivered(p2), dest(p1,X1), dest(p2,X1), in(p1,X1), in(p2,X1) | 0.0000 | 0 |
| pickup(p1) | 1000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0108 | 0 |
| pickup(p1) | 1000 | grounded TRIM (pddl start) | at(taxi,X1) | 0.0108 | 0 |
| pickup(p1) | 1000 | CDL + Unroll(R, beta) | at(p1,X1), at(p2,X1), delivered(p1), delivered(p2), dest(p1,X1), dest(p2,X1), in(p2,X1) | 0.0800 | 2007 |
| pickup(p1) | 1000 | CDL own abstraction | none | 0.1666 | 0 |
| pickup(p1) | 1000 | full ground state | at(p1,X1), at(p2,X1), at(taxi,X1), delivered(p1), delivered(p2), dest(p1,X1), dest(p2,X1), in(p1,X1), in(p2,X1) | 0.0000 | 0 |
| pickup(p1) | 3000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0108 | 1 |
| pickup(p1) | 3000 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0032 | 1 |
| pickup(p1) | 3000 | CDL + Unroll(R, beta) | at(p1,X1), delivered(p1), dest(p1,X1), dest(p2,X1), in(p2,X1) | 0.0918 | 1975 |
| pickup(p1) | 3000 | CDL own abstraction | none | 0.1666 | 0 |
| pickup(p1) | 3000 | full ground state | at(p1,X1), at(p2,X1), at(taxi,X1), delivered(p1), delivered(p2), dest(p1,X1), dest(p2,X1), in(p1,X1), in(p2,X1) | 0.0000 | 0 |
| pickup(p1) | 9709 | grounded TRIM (empty start) | at(p1,X1), at(taxi,X1) | 0.0032 | 7 |
| pickup(p1) | 9709 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0032 | 5 |
| pickup(p1) | 9709 | CDL + Unroll(R, beta) | at(p1,X1), delivered(p1), dest(p1,X1), in(p2,X1) | 0.1666 | 2005 |
| pickup(p1) | 9709 | CDL own abstraction | none | 0.1666 | 0 |
| pickup(p1) | 9709 | full ground state | at(p1,X1), at(p2,X1), at(taxi,X1), delivered(p1), delivered(p2), dest(p1,X1), dest(p2,X1), in(p1,X1), in(p2,X1) | 0.0000 | 0 |
