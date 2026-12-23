# CDL vs grounded TRIM, taxi, 4 passengers, seed 0, CMI threshold 0.02, 30000 gradient steps

| ground operator | train rows | method | kept | held-out conflict rate | s |
|---|---|---|---|---|---|
| drop(p1) | 1000 | grounded TRIM (empty start) | none | 0.1616 | 0 |
| drop(p1) | 1000 | grounded TRIM (pddl start) | none | 0.1616 | 1 |
| drop(p1) | 1000 | CDL + Unroll(R, beta) | at(p1,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 5026 |
| drop(p1) | 1000 | CDL own abstraction | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
| drop(p1) | 1000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
| drop(p1) | 3000 | grounded TRIM (empty start) | none | 0.1616 | 0 |
| drop(p1) | 3000 | grounded TRIM (pddl start) | none | 0.1616 | 2 |
| drop(p1) | 3000 | CDL + Unroll(R, beta) | at(p1,X1), at(p4,X1), delivered(p1), delivered(p2), delivered(p3), dest(p2,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0842 | 4800 |
| drop(p1) | 3000 | CDL own abstraction | none | 0.1616 | 0 |
| drop(p1) | 3000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
| drop(p1) | 10000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0092 | 10 |
| drop(p1) | 10000 | grounded TRIM (pddl start) | at(taxi,X1), dest(p1,X1) | 0.0000 | 7 |
| drop(p1) | 10000 | CDL + Unroll(R, beta) | at(p1,X1), delivered(p1), delivered(p2), delivered(p3), in(p1,X1), in(p3,X1) | 0.1616 | 4343 |
| drop(p1) | 10000 | CDL own abstraction | none | 0.1616 | 0 |
| drop(p1) | 10000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
| pickup(p1) | 1000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0068 | 1 |
| pickup(p1) | 1000 | grounded TRIM (pddl start) | at(taxi,X1) | 0.0068 | 1 |
| pickup(p1) | 1000 | CDL + Unroll(R, beta) | at(p1,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p4,X1) | 0.1562 | 3974 |
| pickup(p1) | 1000 | CDL own abstraction | none | 0.1674 | 0 |
| pickup(p1) | 1000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
| pickup(p1) | 3000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0068 | 2 |
| pickup(p1) | 3000 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0016 | 1 |
| pickup(p1) | 3000 | CDL + Unroll(R, beta) | delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p3,X1), in(p4,X1) | 0.1562 | 3617 |
| pickup(p1) | 3000 | CDL own abstraction | none | 0.1674 | 0 |
| pickup(p1) | 3000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
| pickup(p1) | 8594 | grounded TRIM (empty start) | at(taxi,X1) | 0.0068 | 5 |
| pickup(p1) | 8594 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0016 | 4 |
| pickup(p1) | 8594 | CDL + Unroll(R, beta) | delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p3,X1), in(p4,X1) | 0.1562 | 3599 |
| pickup(p1) | 8594 | CDL own abstraction | none | 0.1674 | 0 |
| pickup(p1) | 8594 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
