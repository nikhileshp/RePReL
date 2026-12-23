# CDL vs grounded TRIM, taxi, 4 passengers, seed 2, CMI threshold 0.02, 30000 gradient steps

| ground operator | train rows | method | kept | held-out conflict rate | s |
|---|---|---|---|---|---|
| drop(p1) | 1000 | grounded TRIM (empty start) | none | 0.1656 | 0 |
| drop(p1) | 1000 | grounded TRIM (pddl start) | none | 0.1656 | 0 |
| drop(p1) | 1000 | CDL + Unroll(R, beta) | none | 0.1656 | 5024 |
| drop(p1) | 1000 | CDL own abstraction | at(p1,X1), delivered(p1), delivered(p4), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p4,X1) | 0.0692 | 0 |
| drop(p1) | 1000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
| drop(p1) | 3000 | grounded TRIM (empty start) | none | 0.1656 | 0 |
| drop(p1) | 3000 | grounded TRIM (pddl start) | none | 0.1656 | 2 |
| drop(p1) | 3000 | CDL + Unroll(R, beta) | none | 0.1656 | 4791 |
| drop(p1) | 3000 | CDL own abstraction | none | 0.1656 | 0 |
| drop(p1) | 3000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
| drop(p1) | 10000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0046 | 8 |
| drop(p1) | 10000 | grounded TRIM (pddl start) | at(taxi,X1), dest(p1,X1) | 0.0000 | 8 |
| drop(p1) | 10000 | CDL + Unroll(R, beta) | none | 0.1656 | 4363 |
| drop(p1) | 10000 | CDL own abstraction | at(p1,X1), delivered(p1), delivered(p4), dest(p4,X1), in(p1,X1), in(p4,X1) | 0.0998 | 0 |
| drop(p1) | 10000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
| pickup(p1) | 1000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0082 | 1 |
| pickup(p1) | 1000 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0018 | 1 |
| pickup(p1) | 1000 | CDL + Unroll(R, beta) | dest(p4,X1), in(p1,X1), in(p4,X1) | 0.1612 | 4099 |
| pickup(p1) | 1000 | CDL own abstraction | none | 0.1612 | 0 |
| pickup(p1) | 1000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
| pickup(p1) | 3000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0082 | 2 |
| pickup(p1) | 3000 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0018 | 2 |
| pickup(p1) | 3000 | CDL + Unroll(R, beta) | delivered(p1), dest(p3,X1), in(p1,X1), in(p4,X1) | 0.1612 | 3687 |
| pickup(p1) | 3000 | CDL own abstraction | none | 0.1612 | 0 |
| pickup(p1) | 3000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
| pickup(p1) | 8188 | grounded TRIM (empty start) | at(taxi,X1) | 0.0082 | 4 |
| pickup(p1) | 8188 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0018 | 4 |
| pickup(p1) | 8188 | CDL + Unroll(R, beta) | dest(p3,X1), in(p1,X1), in(p4,X1) | 0.1612 | 3668 |
| pickup(p1) | 8188 | CDL own abstraction | none | 0.1612 | 0 |
| pickup(p1) | 8188 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
