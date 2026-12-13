# CDL vs grounded TRIM, taxi, 4 passengers, seed 1, CMI threshold 0.02, 30000 gradient steps

| ground operator | train rows | method | kept | held-out conflict rate | s |
|---|---|---|---|---|---|
| drop(p1) | 1000 | grounded TRIM (empty start) | none | 0.1704 | 0 |
| drop(p1) | 1000 | grounded TRIM (pddl start) | none | 0.1704 | 1 |
| drop(p1) | 1000 | CDL + Unroll(R, beta) | none | 0.1704 | 5053 |
| drop(p1) | 1000 | CDL own abstraction | none | 0.1704 | 0 |
| drop(p1) | 1000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
| drop(p1) | 3000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0124 | 2 |
| drop(p1) | 3000 | grounded TRIM (pddl start) | at(taxi,X1), dest(p1,X1) | 0.0000 | 2 |
| drop(p1) | 3000 | CDL + Unroll(R, beta) | none | 0.1704 | 4843 |
| drop(p1) | 3000 | CDL own abstraction | none | 0.1704 | 0 |
| drop(p1) | 3000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
| drop(p1) | 10000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0124 | 9 |
| drop(p1) | 10000 | grounded TRIM (pddl start) | at(taxi,X1), dest(p1,X1) | 0.0000 | 7 |
| drop(p1) | 10000 | CDL + Unroll(R, beta) | dest(p2,X1) | 0.1328 | 4316 |
| drop(p1) | 10000 | CDL own abstraction | none | 0.1704 | 0 |
| drop(p1) | 10000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
| pickup(p1) | 1000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0058 | 1 |
| pickup(p1) | 1000 | grounded TRIM (pddl start) | at(taxi,X1) | 0.0058 | 0 |
| pickup(p1) | 1000 | CDL + Unroll(R, beta) | at(p3,X1), at(p4,X1), delivered(p2), delivered(p3), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p4,X1) | 0.1684 | 4072 |
| pickup(p1) | 1000 | CDL own abstraction | none | 0.1758 | 0 |
| pickup(p1) | 1000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
| pickup(p1) | 3000 | grounded TRIM (empty start) | at(taxi,X1) | 0.0058 | 2 |
| pickup(p1) | 3000 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0016 | 1 |
| pickup(p1) | 3000 | CDL + Unroll(R, beta) | delivered(p3), dest(p1,X1), dest(p2,X1), dest(p4,X1), in(p2,X1), in(p4,X1) | 0.1752 | 3667 |
| pickup(p1) | 3000 | CDL own abstraction | none | 0.1758 | 0 |
| pickup(p1) | 3000 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
| pickup(p1) | 8344 | grounded TRIM (empty start) | at(taxi,X1) | 0.0058 | 5 |
| pickup(p1) | 8344 | grounded TRIM (pddl start) | at(p1,X1), at(taxi,X1) | 0.0016 | 4 |
| pickup(p1) | 8344 | CDL + Unroll(R, beta) | delivered(p3), dest(p4,X1), in(p2,X1) | 0.1758 | 3621 |
| pickup(p1) | 8344 | CDL own abstraction | none | 0.1758 | 0 |
| pickup(p1) | 8344 | full ground state | at(p1,X1), at(p2,X1), at(p3,X1), at(p4,X1), at(taxi,X1), delivered(p1), delivered(p2), delivered(p3), delivered(p4), dest(p1,X1), dest(p2,X1), dest(p3,X1), dest(p4,X1), in(p1,X1), in(p2,X1), in(p3,X1), in(p4,X1) | 0.0000 | 0 |
