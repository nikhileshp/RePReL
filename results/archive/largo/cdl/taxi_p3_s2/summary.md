# CDL vs grounded TRIM, taxi, 3 passengers, seed 2, CMI threshold 0.02, 30000 gradient steps

| ground operator | train rows | method | kept | held-out conflict rate | s |
|---|---|---|---|---|---|
| drop(p1) | 1000 | grounded TRIM (empty start) | none | 0.1646 | 0 |
| drop(p1) | 1000 | grounded TRIM (pddl start) | none | 0.1646 | 0 |
| drop(p1) | 1000 | CDL + Unroll(R, beta) | at(p1,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 3435 |
| drop(p1) | 1000 | CDL own abstraction | none | 0.1646 | 0 |
| drop(p1) | 1000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
| drop(p1) | 3000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0070 | 2 |
| drop(p1) | 3000 | grounded TRIM (pddl start) | at(taxi,X1), dest(p1,X1) | 0.0000 | 2 |
| drop(p1) | 3000 | CDL + Unroll(R, beta) | delivered(p3) | 0.1646 | 3410 |
| drop(p1) | 3000 | CDL own abstraction | none | 0.1646 | 0 |
| drop(p1) | 3000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
| drop(p1) | 10000 | grounded TRIM (empty start) | at(taxi,X1), dest(p1,X1) | 0.0000 | 8 |
| drop(p1) | 10000 | grounded TRIM (pddl start) | at(taxi,X1), dest(p1,X1) | 0.0000 | 5 |
| drop(p1) | 10000 | CDL + Unroll(R, beta) | delivered(p3) | 0.1646 | 3244 |
| drop(p1) | 10000 | CDL own abstraction | none | 0.1646 | 0 |
| drop(p1) | 10000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
| pickup(p1) | 1000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0076 | 0 |
| pickup(p1) | 1000 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0020 | 1 |
| pickup(p1) | 1000 | CDL + Unroll(R, beta) | at(p3,X1), delivered(p1), delivered(p3), dest(p2,X1), dest(p3,X1), in(p2,X1) | 0.1432 | 3134 |
| pickup(p1) | 1000 | CDL own abstraction | none | 0.1638 | 0 |
| pickup(p1) | 1000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
| pickup(p1) | 3000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0076 | 2 |
| pickup(p1) | 3000 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0020 | 1 |
| pickup(p1) | 3000 | CDL + Unroll(R, beta) | at(p1,X1), at(p2,X1), at(p3,X1), delivered(p2), delivered(p3), dest(p2,X1), dest(p3,X1), in(p1,X1) | 0.1290 | 2888 |
| pickup(p1) | 3000 | CDL own abstraction | none | 0.1638 | 0 |
| pickup(p1) | 3000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
| pickup(p1) | 9139 | grounded TRIM (empty start) | at(p1,X1), at(taxi,X1) | 0.0020 | 9 |
| pickup(p1) | 9139 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0020 | 4 |
| pickup(p1) | 9139 | CDL + Unroll(R, beta) | at(p1,X1), at(p3,X1), delivered(p3), dest(p3,X1) | 0.1486 | 2921 |
| pickup(p1) | 9139 | CDL own abstraction | none | 0.1638 | 0 |
| pickup(p1) | 9139 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
