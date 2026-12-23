# CDL vs grounded TRIM, office, seed 2, CMI threshold 0.02, 30000 gradient steps

| ground operator | train rows | method | kept | held-out conflict rate | s |
|---|---|---|---|---|---|
| deliver(coffee) | 1000 | grounded TRIM (empty start) | at(agent,X1) | 0.0000 | 2 |
| deliver(coffee) | 1000 | grounded TRIM (pddl start) | at(agent,X1) | 0.0000 | 1 |
| deliver(coffee) | 1000 | CDL + Unroll(R, beta) | at(c,X1), at(d,X1), delivered(b), delivered(d), delivered(mail), delivered(office), with(b), with(c), with(d) | 0.6572 | 7820 |
| deliver(coffee) | 1000 | CDL own abstraction | none | 1.0000 | 0 |
| deliver(coffee) | 1000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
| deliver(coffee) | 3000 | grounded TRIM (empty start) | at(agent,X1) | 0.0000 | 4 |
| deliver(coffee) | 3000 | grounded TRIM (pddl start) | at(agent,X1) | 0.0000 | 2 |
| deliver(coffee) | 3000 | CDL + Unroll(R, beta) | at(c,X1), at(d,X1), delivered(b), delivered(d), delivered(mail), delivered(office), with(b), with(c), with(d) | 0.6572 | 7001 |
| deliver(coffee) | 3000 | CDL own abstraction | none | 1.0000 | 0 |
| deliver(coffee) | 3000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
| deliver(coffee) | 10000 | grounded TRIM (empty start) | at(agent,X1) | 0.0000 | 14 |
| deliver(coffee) | 10000 | grounded TRIM (pddl start) | at(agent,X1) | 0.0000 | 8 |
| deliver(coffee) | 10000 | CDL + Unroll(R, beta) | at(c,X1), at(d,X1), delivered(b), delivered(d), delivered(mail), delivered(office), with(b), with(c) | 0.6712 | 6205 |
| deliver(coffee) | 10000 | CDL own abstraction | none | 1.0000 | 0 |
| deliver(coffee) | 10000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
| pickup(coffee) | 1000 | grounded TRIM (empty start) | at(agent,X1) | 0.0000 | 1 |
| pickup(coffee) | 1000 | grounded TRIM (pddl start) | at(agent,X1) | 0.0000 | 1 |
| pickup(coffee) | 1000 | CDL + Unroll(R, beta) | at(c,X1), at(d,X1), delivered(b), delivered(d), delivered(mail), delivered(office), with(b), with(c) | 0.9116 | 5567 |
| pickup(coffee) | 1000 | CDL own abstraction | none | 1.0000 | 0 |
| pickup(coffee) | 1000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
| pickup(coffee) | 3000 | grounded TRIM (empty start) | at(agent,X1) | 0.0000 | 3 |
| pickup(coffee) | 3000 | grounded TRIM (pddl start) | at(agent,X1) | 0.0000 | 2 |
| pickup(coffee) | 3000 | CDL + Unroll(R, beta) | at(c,X1), at(d,X1), delivered(b), delivered(d), delivered(mail), delivered(office), with(b), with(c), with(d), with(mail) | 0.6776 | 4803 |
| pickup(coffee) | 3000 | CDL own abstraction | none | 1.0000 | 0 |
| pickup(coffee) | 3000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
| pickup(coffee) | 10000 | grounded TRIM (empty start) | at(agent,X1) | 0.0000 | 8 |
| pickup(coffee) | 10000 | grounded TRIM (pddl start) | at(agent,X1) | 0.0000 | 6 |
| pickup(coffee) | 10000 | CDL + Unroll(R, beta) | at(c,X1), at(d,X1), delivered(b), delivered(d), delivered(mail), delivered(office), with(b), with(c), with(d), with(mail) | 0.6776 | 4770 |
| pickup(coffee) | 10000 | CDL own abstraction | none | 1.0000 | 0 |
| pickup(coffee) | 10000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
