# CDL vs grounded TRIM, taxi, 2 passengers, seed 2, CMI threshold 0.02, 30000 gradient steps

| ground operator | train rows | method | kept | held-out conflict rate | s |
|---|---|---|---|---|---|
| drop(p1) | 1000 | grounded TRIM (empty start) | none | 0.1652 | 0 |
| drop(p1) | 1000 | grounded TRIM (pddl start) | none | 0.1652 | 0 |
| drop(p1) | 1000 | CDL + Unroll(R, beta) | at(p1,X1), at(p2,X1), delivered(p1), delivered(p2), dest(p1,X1), dest(p2,X1), in(p2,X1) | 0.0518 | 2235 |
| drop(p1) | 1000 | CDL own abstraction | none | 0.1652 | 0 |
| drop(p1) | 1000 | full ground state | at(p1,X1), at(p2,X1), at(taxi,X1), delivered(p1), delivered(p2), dest(p1,X1), dest(p2,X1), in(p1,X1), in(p2,X1) | 0.0000 | 0 |
| drop(p1) | 3000 | grounded TRIM (empty start) | none | 0.1652 | 0 |
| drop(p1) | 3000 | grounded TRIM (pddl start) | none | 0.1652 | 1 |
| drop(p1) | 3000 | CDL + Unroll(R, beta) | at(p2,X1), delivered(p1), delivered(p2), dest(p1,X1), dest(p2,X1), in(p1,X1), in(p2,X1) | 0.0518 | 2054 |
| drop(p1) | 3000 | CDL own abstraction | none | 0.1652 | 0 |
| drop(p1) | 3000 | full ground state | at(p1,X1), at(p2,X1), at(taxi,X1), delivered(p1), delivered(p2), dest(p1,X1), dest(p2,X1), in(p1,X1), in(p2,X1) | 0.0000 | 0 |
| drop(p1) | 10000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0126 | 5 |
| drop(p1) | 10000 | grounded TRIM (pddl start) | at(taxi,X1), dest(p1,X1) | 0.0000 | 4 |
| drop(p1) | 10000 | CDL + Unroll(R, beta) | none | 0.1652 | 2129 |
| drop(p1) | 10000 | CDL own abstraction | delivered(p1), delivered(p2), dest(p2,X1), in(p1,X1), in(p2,X1) | 0.1232 | 0 |
| drop(p1) | 10000 | full ground state | at(p1,X1), at(p2,X1), at(taxi,X1), delivered(p1), delivered(p2), dest(p1,X1), dest(p2,X1), in(p1,X1), in(p2,X1) | 0.0000 | 0 |
| pickup(p1) | 1000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0066 | 0 |
| pickup(p1) | 1000 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0016 | 0 |
| pickup(p1) | 1000 | CDL + Unroll(R, beta) | at(taxi,X1), delivered(p1), delivered(p2), dest(p1,X1), in(p1,X1) | 0.0040 | 2010 |
| pickup(p1) | 1000 | CDL own abstraction | none | 0.1720 | 0 |
| pickup(p1) | 1000 | full ground state | at(p1,X1), at(p2,X1), at(taxi,X1), delivered(p1), delivered(p2), dest(p1,X1), dest(p2,X1), in(p1,X1), in(p2,X1) | 0.0000 | 0 |
| pickup(p1) | 3000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0066 | 1 |
| pickup(p1) | 3000 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0016 | 1 |
| pickup(p1) | 3000 | CDL + Unroll(R, beta) | at(p2,X1), at(taxi,X1), delivered(p1), delivered(p2), in(p1,X1), in(p2,X1) | 0.0042 | 1982 |
| pickup(p1) | 3000 | CDL own abstraction | none | 0.1720 | 0 |
| pickup(p1) | 3000 | full ground state | at(p1,X1), at(p2,X1), at(taxi,X1), delivered(p1), delivered(p2), dest(p1,X1), dest(p2,X1), in(p1,X1), in(p2,X1) | 0.0000 | 0 |
| pickup(p1) | 9522 | grounded TRIM (empty start) | at(taxi,X1) | 0.0066 | 4 |
| pickup(p1) | 9522 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0016 | 3 |
| pickup(p1) | 9522 | CDL + Unroll(R, beta) | at(taxi,X1), delivered(p1), delivered(p2), in(p1,X1) | 0.0058 | 2028 |
| pickup(p1) | 9522 | CDL own abstraction | none | 0.1720 | 0 |
| pickup(p1) | 9522 | full ground state | at(p1,X1), at(p2,X1), at(taxi,X1), delivered(p1), delivered(p2), dest(p1,X1), dest(p2,X1), in(p1,X1), in(p2,X1) | 0.0000 | 0 |
