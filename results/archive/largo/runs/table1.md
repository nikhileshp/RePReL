# Learned kept sets vs hand-written D-FOCI

Kept = model-irrelevant abstraction read off the refined graph (main result). Recall leaves out atoms constant inside the operator. a*-drop only where (s,a) coverage >= 90%.

| domain | operator | start | seeds | stop test passed | recall of hand set | extra kept nodes (seeds) | a*-drop (seeds with coverage) |
|---|---|---|---|---|---|---|---|
| taxi | pickup | empty | 5 | 5/5 | 1.00 | at(Q,L) (5), dest(Q,L) (5), ∃L.at(taxi,L)∧at(Q,L) (5), delivered(Q) (5), ∃L.at(taxi,L)∧at(P,L) (5), ∃L.at(taxi,L)∧dest(Q,L) (4), ∃L.at(P,L)∧dest(Q,L) (2) | coverage too low |
| taxi | pickup | pddl | 5 | 5/5 | 1.00 | dest(Q,L) (5), at(Q,L) (5), delivered(Q) (4), ∃L.at(taxi,L)∧dest(Q,L) (2), ∃L.at(P,L)∧dest(Q,L) (1) | coverage too low |
| taxi | drop | empty | 5 | 5/5 | 1.00 | ∃L.at(taxi,L)∧dest(P,L) (5) | at(taxi,L), dest(P,L) (5) |
| taxi | drop | pddl | 5 | 5/5 | 1.00 | none | at(taxi,L), dest(P,L) (5) |
| office | pickup | empty | 5 | 5/5 | 1.00 | none | at(X,L), at(agent,L) (5) |
| office | pickup | pddl | 5 | 5/5 | 1.00 | none | at(X,L), at(agent,L) (5) |
| office | deliver | empty | 5 | 5/5 | 0.50 | none | at(agent,L) (5) |
| office | deliver | pddl | 5 | 5/5 | 1.00 | none | at(agent,L), office(L) (5) |
| boxworld | pick_key | empty | 5 | 5/5 | 0.27 | at(K,L) (5), neighbor(Dir,K) (5), at(agent,L) (5), at(Q,L) (5), at(Lock,L) (1), direction(Lock,Dir) (1) | coverage too low |
| boxworld | pick_key | pddl | 5 | 5/5 | 0.27 | at(K,L) (5), neighbor(Dir,K) (5), at(agent,L) (5), at(Q,L) (5), at(Lock,L) (1), direction(Lock,Dir) (1) | coverage too low |
| boxworld | unlock | empty | 5 | 5/5 | 0.00 | at(Key,L) (5), at(agent,L) (5), neighbor(Dir,L) (5) | coverage too low |
| boxworld | unlock | pddl | 5 | 5/5 | 0.00 | at(Key,L) (5), at(agent,L) (5), neighbor(Dir,L) (5) | coverage too low |
