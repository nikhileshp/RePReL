# Grounded TRIM on taxi, 15000 rows per ground operator

| ground operator | seed | start | kept | abstract states | no cex left | rows | s |
|---|---|---|---|---|---|---|---|
| drop(p1) | 0 | empty | at(taxi,X1) | 55 | no | 15000 | 14 |
| drop(p1) | 0 | pddl | at(taxi,X1), dest(p1,X1) | 219 | yes | 15000 | 11 |
| drop(p2) | 0 | empty | at(taxi,X1), dest(p2,X1) | 219 | yes | 15000 | 17 |
| drop(p2) | 0 | pddl | at(taxi,X1), dest(p2,X1) | 219 | yes | 15000 | 9 |
| drop(p3) | 0 | empty | at(taxi,X1), dest(p3,X1) | 215 | yes | 15000 | 16 |
| drop(p3) | 0 | pddl | at(taxi,X1), dest(p3,X1) | 215 | yes | 15000 | 8 |
| pickup(p1) | 0 | empty | at(p1,X1), at(taxi,X1) | 220 | no | 14087 | 15 |
| pickup(p1) | 0 | pddl | at(p1,X1), at(taxi,X1) | 220 | no | 14087 | 9 |
| pickup(p2) | 0 | empty | at(p2,X1), at(taxi,X1) | 220 | no | 13549 | 13 |
| pickup(p2) | 0 | pddl | at(p2,X1), at(taxi,X1) | 220 | no | 13549 | 10 |
| pickup(p3) | 0 | empty | at(p3,X1), at(taxi,X1) | 220 | yes | 15000 | 20 |
| pickup(p3) | 0 | pddl | at(p3,X1), at(taxi,X1) | 220 | yes | 15000 | 9 |
| drop(p1) | 1 | empty | at(taxi,X1), dest(p1,X1) | 220 | yes | 15000 | 18 |
| drop(p1) | 1 | pddl | at(taxi,X1), dest(p1,X1) | 220 | yes | 15000 | 9 |
| drop(p2) | 1 | empty | at(taxi,X1) | 55 | no | 15000 | 11 |
| drop(p2) | 1 | pddl | at(taxi,X1), dest(p2,X1) | 220 | yes | 15000 | 10 |
| drop(p3) | 1 | empty | at(taxi,X1), dest(p3,X1) | 217 | yes | 15000 | 18 |
| drop(p3) | 1 | pddl | at(taxi,X1), dest(p3,X1) | 217 | yes | 15000 | 10 |
| pickup(p1) | 1 | empty | at(taxi,X1) | 55 | no | 14278 | 10 |
| pickup(p1) | 1 | pddl | at(p1,X1), at(taxi,X1) | 220 | no | 14278 | 8 |
| pickup(p2) | 1 | empty | at(p2,X1), at(taxi,X1) | 220 | no | 13916 | 18 |
| pickup(p2) | 1 | pddl | at(p2,X1), at(taxi,X1) | 220 | no | 13916 | 8 |
| pickup(p3) | 1 | empty | at(p3,X1), at(taxi,X1) | 220 | yes | 15000 | 18 |
| pickup(p3) | 1 | pddl | at(p3,X1), at(taxi,X1) | 220 | yes | 15000 | 12 |
| drop(p1) | 2 | empty | at(taxi,X1), dest(p1,X1) | 220 | yes | 15000 | 17 |
| drop(p1) | 2 | pddl | at(taxi,X1), dest(p1,X1) | 220 | yes | 15000 | 11 |
| drop(p2) | 2 | empty | at(taxi,X1) | 55 | no | 15000 | 11 |
| drop(p2) | 2 | pddl | at(taxi,X1), dest(p2,X1) | 220 | yes | 15000 | 12 |
| drop(p3) | 2 | empty | at(taxi,X1), dest(p3,X1) | 217 | yes | 15000 | 13 |
| drop(p3) | 2 | pddl | at(taxi,X1), dest(p3,X1) | 217 | yes | 15000 | 10 |
| pickup(p1) | 2 | empty | at(p1,X1), at(taxi,X1) | 220 | no | 14139 | 14 |
| pickup(p1) | 2 | pddl | at(p1,X1), at(taxi,X1) | 220 | no | 14139 | 11 |
| pickup(p2) | 2 | empty | at(p2,X1), at(taxi,X1) | 220 | no | 14312 | 17 |
| pickup(p2) | 2 | pddl | at(p2,X1), at(taxi,X1) | 220 | no | 14312 | 6 |
| pickup(p3) | 2 | empty | at(p3,X1), at(taxi,X1) | 220 | yes | 15000 | 18 |
| pickup(p3) | 2 | pddl | at(p3,X1), at(taxi,X1) | 220 | yes | 15000 | 9 |
| drop(p1) | 3 | empty | at(taxi,X1), dest(p1,X1) | 212 | yes | 15000 | 16 |
| drop(p1) | 3 | pddl | at(taxi,X1), dest(p1,X1) | 212 | yes | 15000 | 11 |
| drop(p2) | 3 | empty | at(taxi,X1) | 55 | no | 15000 | 10 |
| drop(p2) | 3 | pddl | at(taxi,X1), dest(p2,X1) | 215 | yes | 15000 | 10 |
| drop(p3) | 3 | empty | at(taxi,X1), dest(p3,X1) | 219 | yes | 15000 | 16 |
| drop(p3) | 3 | pddl | at(taxi,X1), dest(p3,X1) | 219 | yes | 15000 | 9 |
| pickup(p1) | 3 | empty | at(p1,X1), at(taxi,X1) | 219 | no | 14183 | 14 |
| pickup(p1) | 3 | pddl | at(p1,X1), at(taxi,X1) | 219 | no | 14183 | 12 |
| pickup(p2) | 3 | empty | at(p2,X1), at(taxi,X1) | 220 | no | 14493 | 18 |
| pickup(p2) | 3 | pddl | at(p2,X1), at(taxi,X1) | 220 | no | 14493 | 8 |
| pickup(p3) | 3 | empty | at(p3,X1), at(taxi,X1) | 220 | yes | 15000 | 15 |
| pickup(p3) | 3 | pddl | at(p3,X1), at(taxi,X1) | 220 | yes | 15000 | 9 |
| drop(p1) | 4 | empty | at(taxi,X1) | 55 | no | 15000 | 10 |
| drop(p1) | 4 | pddl | at(taxi,X1), dest(p1,X1) | 212 | yes | 15000 | 7 |
| drop(p2) | 4 | empty | at(taxi,X1), dest(p2,X1) | 217 | yes | 15000 | 11 |
| drop(p2) | 4 | pddl | at(taxi,X1), dest(p2,X1) | 217 | yes | 15000 | 8 |
| drop(p3) | 4 | empty | at(taxi,X1), dest(p3,X1) | 217 | yes | 15000 | 15 |
| drop(p3) | 4 | pddl | at(taxi,X1), dest(p3,X1) | 217 | yes | 15000 | 14 |
| pickup(p1) | 4 | empty | at(taxi,X1) | 55 | no | 14060 | 14 |
| pickup(p1) | 4 | pddl | at(p1,X1), at(taxi,X1) | 220 | no | 14060 | 9 |
| pickup(p2) | 4 | empty | at(p2,X1), at(taxi,X1) | 220 | no | 14176 | 13 |
| pickup(p2) | 4 | pddl | at(p2,X1), at(taxi,X1) | 220 | no | 14176 | 8 |
| pickup(p3) | 4 | empty | at(p3,X1), at(taxi,X1) | 220 | yes | 15000 | 10 |
| pickup(p3) | 4 | pddl | at(p3,X1), at(taxi,X1) | 220 | yes | 15000 | 7 |
