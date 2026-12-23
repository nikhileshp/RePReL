# CDL vs grounded TRIM, office, seed 1, CMI threshold 0.02, 30000 gradient steps

| ground operator | train rows | method | kept | held-out conflict rate | s |
|---|---|---|---|---|---|
| deliver(coffee) | 1000 | grounded TRIM (empty start) | at(agent,X1) | 0.0000 | 2 |
| deliver(coffee) | 1000 | grounded TRIM (pddl start) | at(agent,X1) | 0.0000 | 1 |
| deliver(coffee) | 1000 | CDL + Unroll(R, beta) | at(a,X1), at(b,X1), at(d,X1), at(office,X1), delivered(b), with(office) | 0.9852 | 7818 |
| deliver(coffee) | 1000 | CDL own abstraction | none | 1.0000 | 0 |
| deliver(coffee) | 1000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
| deliver(coffee) | 3000 | grounded TRIM (empty start) | at(agent,X1) | 0.0000 | 4 |
| deliver(coffee) | 3000 | grounded TRIM (pddl start) | at(agent,X1) | 0.0000 | 2 |
| deliver(coffee) | 3000 | CDL + Unroll(R, beta) | at(a,X1), at(b,X1), at(d,X1), at(office,X1), delivered(b), with(office) | 0.9852 | 6962 |
| deliver(coffee) | 3000 | CDL own abstraction | none | 1.0000 | 0 |
| deliver(coffee) | 3000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
| deliver(coffee) | 10000 | grounded TRIM (empty start) | at(agent,X1) | 0.0000 | 12 |
| deliver(coffee) | 10000 | grounded TRIM (pddl start) | at(agent,X1) | 0.0000 | 8 |
| deliver(coffee) | 10000 | CDL + Unroll(R, beta) | at(a,X1), at(b,X1), at(d,X1), at(office,X1), delivered(b), with(d), with(office) | 0.9224 | 6208 |
| deliver(coffee) | 10000 | CDL own abstraction | none | 1.0000 | 0 |
| deliver(coffee) | 10000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
| pickup(coffee) | 1000 | grounded TRIM (empty start) | none | 1.0000 | 0 |
| pickup(coffee) | 1000 | grounded TRIM (pddl start) | none | 1.0000 | 1 |
| pickup(coffee) | 1000 | CDL + Unroll(R, beta) | at(a,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(b), with(a), with(b), with(office) | 0.6696 | 5597 |
| pickup(coffee) | 1000 | CDL own abstraction | at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), delivered(c), with(a), with(c), with(office) | 0.5962 | 0 |
| pickup(coffee) | 1000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
| pickup(coffee) | 3000 | grounded TRIM (empty start) | at(agent,X1) | 0.0000 | 3 |
| pickup(coffee) | 3000 | grounded TRIM (pddl start) | at(agent,X1) | 0.0000 | 2 |
| pickup(coffee) | 3000 | CDL + Unroll(R, beta) | at(a,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(b), with(a), with(office) | 0.7844 | 4789 |
| pickup(coffee) | 3000 | CDL own abstraction | none | 1.0000 | 0 |
| pickup(coffee) | 3000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
| pickup(coffee) | 10000 | grounded TRIM (empty start) | at(agent,X1) | 0.0000 | 8 |
| pickup(coffee) | 10000 | grounded TRIM (pddl start) | at(agent,X1) | 0.0000 | 6 |
| pickup(coffee) | 10000 | CDL + Unroll(R, beta) | at(a,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), with(a), with(d), with(office) | 0.6962 | 4805 |
| pickup(coffee) | 10000 | CDL own abstraction | at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), delivered(a), delivered(coffee), with(a), with(coffee), with(d), with(office) | 0.6962 | 0 |
| pickup(coffee) | 10000 | full ground state | at(a,X1), at(agent,X1), at(b,X1), at(c,X1), at(coffee,X1), at(d,X1), at(mail,X1), at(office,X1), delivered(a), delivered(b), delivered(c), delivered(coffee), delivered(d), delivered(mail), delivered(office), with(a), with(b), with(c), with(coffee), with(d), with(mail), with(office) | 0.0000 | 0 |
