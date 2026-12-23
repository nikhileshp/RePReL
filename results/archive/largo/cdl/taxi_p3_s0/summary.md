# CDL vs grounded TRIM, taxi, 3 passengers, seed 0, CMI threshold 0.02, 30000 gradient steps

| ground operator | train rows | method | kept | held-out conflict rate | s |
|---|---|---|---|---|---|
| drop(p1) | 1000 | grounded TRIM (empty start) | none | 0.1654 | 0 |
| drop(p1) | 1000 | grounded TRIM (pddl start) | none | 0.1654 | 0 |
| drop(p1) | 1000 | CDL + Unroll(R, beta) | at(p1,X1), at(p2,X1), dest(p1,X1), in(p3,X1) | 0.0482 | 3445 |
| drop(p1) | 1000 | CDL own abstraction | at(p1,X1), at(p2,X1), dest(p1,X1), dest(p2,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0482 | 0 |
| drop(p1) | 1000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
| drop(p1) | 3000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0060 | 2 |
| drop(p1) | 3000 | grounded TRIM (pddl start) | at(taxi,X1), dest(p1,X1) | 0.0000 | 1 |
| drop(p1) | 3000 | CDL + Unroll(R, beta) | at(p2,X1), delivered(p1), delivered(p2), dest(p1,X1), dest(p3,X1), in(p3,X1) | 0.0482 | 3444 |
| drop(p1) | 3000 | CDL own abstraction | none | 0.1654 | 0 |
| drop(p1) | 3000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
| drop(p1) | 10000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0060 | 8 |
| drop(p1) | 10000 | grounded TRIM (pddl start) | at(taxi,X1), dest(p1,X1) | 0.0000 | 5 |
| drop(p1) | 10000 | CDL + Unroll(R, beta) | delivered(p1), delivered(p2), dest(p3,X1), in(p3,X1) | 0.0490 | 3221 |
| drop(p1) | 10000 | CDL own abstraction | none | 0.1654 | 0 |
| drop(p1) | 10000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
| pickup(p1) | 1000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0090 | 1 |
| pickup(p1) | 1000 | grounded TRIM (pddl start) | at(taxi,X1) | 0.0090 | 1 |
| pickup(p1) | 1000 | CDL + Unroll(R, beta) | none | 0.1682 | 3148 |
| pickup(p1) | 1000 | CDL own abstraction | at(p2,X1), delivered(p1), delivered(p2), delivered(p3), in(p2,X1) | 0.1598 | 0 |
| pickup(p1) | 1000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
| pickup(p1) | 3000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0090 | 2 |
| pickup(p1) | 3000 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0028 | 1 |
| pickup(p1) | 3000 | CDL + Unroll(R, beta) | at(p1,X1), dest(p3,X1) | 0.1538 | 2853 |
| pickup(p1) | 3000 | CDL own abstraction | at(p2,X1), delivered(p1), delivered(p2), delivered(p3), in(p2,X1) | 0.1598 | 0 |
| pickup(p1) | 3000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
| pickup(p1) | 9087 | grounded TRIM (empty start) | at(p1,X1), at(taxi,X1) | 0.0028 | 7 |
| pickup(p1) | 9087 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0028 | 4 |
| pickup(p1) | 9087 | CDL + Unroll(R, beta) | none | 0.1682 | 2925 |
| pickup(p1) | 9087 | CDL own abstraction | at(p2,X1), delivered(p1), delivered(p3), in(p2,X1) | 0.1602 | 0 |
| pickup(p1) | 9087 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
