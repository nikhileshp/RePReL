# CDL vs grounded TRIM, office, seed 0, CMI threshold 0.02, 30000 gradient steps

| ground operator | train rows | method | kept | held-out conflict rate | s |
|---|---|---|---|---|---|
| deliver(coffee) | 1000 | grounded TRIM (empty start) | at(agent,X1) | 0.0000 | 2 |
| deliver(coffee) | 1000 | grounded TRIM (pddl start) | at(agent,X1) | 0.0000 | 1 |
| deliver(coffee) | 1000 | CDL + Unroll(R, beta) | at(a,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(d), delivered(mail), with(a), with(b), with(c), with(coffee), with(mail), with(office) | 0.6040 | 7788 |
| deliver(coffee) | 1000 | CDL own abstraction | at(a,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.5836 | 0 |
| deliver(coffee) | 1000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
| deliver(coffee) | 3000 | grounded TRIM (empty start) | at(agent,X1) | 0.0000 | 4 |
| deliver(coffee) | 3000 | grounded TRIM (pddl start) | at(agent,X1) | 0.0000 | 2 |
| deliver(coffee) | 3000 | CDL + Unroll(R, beta) | at(a,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(d), delivered(mail), with(a), with(b), with(c), with(coffee), with(mail), with(office) | 0.6040 | 7075 |
| deliver(coffee) | 3000 | CDL own abstraction | at(a,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.5836 | 0 |
| deliver(coffee) | 3000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
| deliver(coffee) | 10000 | grounded TRIM (empty start) | at(agent,X1) | 0.0000 | 13 |
| deliver(coffee) | 10000 | grounded TRIM (pddl start) | at(agent,X1) | 0.0000 | 8 |
| deliver(coffee) | 10000 | CDL + Unroll(R, beta) | with(a), with(mail) | 0.9104 | 6184 |
| deliver(coffee) | 10000 | CDL own abstraction | at(a,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(mail), with(office) | 0.6040 | 0 |
| deliver(coffee) | 10000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
| pickup(coffee) | 1000 | grounded TRIM (empty start) | at(agent,X1) | 0.0000 | 1 |
| pickup(coffee) | 1000 | grounded TRIM (pddl start) | at(agent,X1) | 0.0000 | 1 |
| pickup(coffee) | 1000 | CDL + Unroll(R, beta) | at(a,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(d), delivered(mail), with(a), with(c), with(coffee), with(mail), with(office) | 0.6832 | 5586 |
| pickup(coffee) | 1000 | CDL own abstraction | at(a,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(c), with(coffee), with(mail), with(office) | 0.6832 | 0 |
| pickup(coffee) | 1000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
| pickup(coffee) | 3000 | grounded TRIM (empty start) | at(agent,X1) | 0.0000 | 3 |
| pickup(coffee) | 3000 | grounded TRIM (pddl start) | at(agent,X1) | 0.0000 | 2 |
| pickup(coffee) | 3000 | CDL + Unroll(R, beta) | at(a,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(d), delivered(mail), with(a), with(c), with(coffee), with(mail), with(office) | 0.6832 | 4828 |
| pickup(coffee) | 3000 | CDL own abstraction | at(a,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(c), with(coffee), with(mail), with(office) | 0.6832 | 0 |
| pickup(coffee) | 3000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
| pickup(coffee) | 10000 | grounded TRIM (empty start) | at(agent,X1) | 0.0000 | 8 |
| pickup(coffee) | 10000 | grounded TRIM (pddl start) | at(agent,X1) | 0.0000 | 6 |
| pickup(coffee) | 10000 | CDL + Unroll(R, beta) | at(a,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(d), delivered(mail), with(a), with(c), with(coffee), with(mail), with(office) | 0.6832 | 4801 |
| pickup(coffee) | 10000 | CDL own abstraction | at(a,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(c), with(coffee), with(mail), with(office) | 0.6832 | 0 |
| pickup(coffee) | 10000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
