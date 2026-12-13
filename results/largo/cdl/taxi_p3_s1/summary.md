# CDL vs grounded TRIM, taxi, 3 passengers, seed 1, CMI threshold 0.02, 30000 gradient steps

| ground operator | train rows | method | kept | held-out conflict rate | s |
|---|---|---|---|---|---|
| drop(p1) | 1000 | grounded TRIM (empty start) | none | 0.1664 | 0 |
| drop(p1) | 1000 | grounded TRIM (pddl start) | none | 0.1664 | 1 |
| drop(p1) | 1000 | CDL + Unroll(R, beta) | at(p2,X1), at(p3,X1), delivered(p1), delivered(p2), delivered(p3), dest(p2,X1), dest(p3,X1), in(p2,X1), in(p3,X1) | 0.0552 | 3460 |
| drop(p1) | 1000 | CDL own abstraction | at(p2,X1), at(p3,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p2,X1), in(p3,X1) | 0.0552 | 0 |
| drop(p1) | 1000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
| drop(p1) | 3000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0076 | 2 |
| drop(p1) | 3000 | grounded TRIM (pddl start) | at(taxi,X1), dest(p1,X1) | 0.0000 | 2 |
| drop(p1) | 3000 | CDL + Unroll(R, beta) | at(p3,X1), dest(p3,X1) | 0.0592 | 3493 |
| drop(p1) | 3000 | CDL own abstraction | at(p3,X1), in(p2,X1) | 0.0842 | 0 |
| drop(p1) | 3000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
| drop(p1) | 10000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0076 | 6 |
| drop(p1) | 10000 | grounded TRIM (pddl start) | at(taxi,X1), dest(p1,X1) | 0.0000 | 5 |
| drop(p1) | 10000 | CDL + Unroll(R, beta) | at(p3,X1), dest(p3,X1) | 0.0592 | 3237 |
| drop(p1) | 10000 | CDL own abstraction | at(p3,X1), in(p2,X1) | 0.0842 | 0 |
| drop(p1) | 10000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
| pickup(p1) | 1000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0126 | 1 |
| pickup(p1) | 1000 | grounded TRIM (pddl start) | at(taxi,X1) | 0.0126 | 1 |
| pickup(p1) | 1000 | CDL + Unroll(R, beta) | none | 0.1660 | 3111 |
| pickup(p1) | 1000 | CDL own abstraction | none | 0.1660 | 0 |
| pickup(p1) | 1000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
| pickup(p1) | 3000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0126 | 2 |
| pickup(p1) | 3000 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0058 | 1 |
| pickup(p1) | 3000 | CDL + Unroll(R, beta) | none | 0.1660 | 2848 |
| pickup(p1) | 3000 | CDL own abstraction | none | 0.1660 | 0 |
| pickup(p1) | 3000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
| pickup(p1) | 9278 | grounded TRIM (empty start) | at(taxi,X1) | 0.0126 | 5 |
| pickup(p1) | 9278 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0058 | 4 |
| pickup(p1) | 9278 | CDL + Unroll(R, beta) | none | 0.1660 | 2868 |
| pickup(p1) | 9278 | CDL own abstraction | none | 0.1660 | 0 |
| pickup(p1) | 9278 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), in(p1,X1), in(p2,X1), in(p3,X1) | 0.0000 | 0 |
