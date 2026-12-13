# TRIM: taxi pickup, seed 0, start empty, 15000 rows

Candidate columns (19): at(taxi,Location), at(P,Location), in(P,taxi), dest(P,Location), delivered(P), at(Q,Location), in(Q,taxi), dest(Q,Location), delivered(Q), wall(Location,Dir), exists Location. at(taxi,Location) & at(P,Location), exists Location. at(taxi,Location) & dest(P,Location), exists Location. at(taxi,Location) & at(Q,Location), exists Location. at(taxi,Location) & dest(Q,Location), exists Location. at(P,Location) & dest(P,Location), exists Location. at(P,Location) & at(Q,Location), exists Location. at(P,Location) & dest(Q,Location), exists Location. dest(P,Location) & at(Q,Location), exists Location. dest(P,Location) & dest(Q,Location)

## Round 0 (start)
edges: 0; kept: -; abstract states: 1; targets with conflicts: reward, terminated

## Round 1
- target `reward`: +exists Location. at(taxi,Location) & at(Q,Location) (derived tie); +exists Location. at(taxi,Location) & at(P,Location) (derived tie); +at(P,Location) (cover); +at(taxi,Location) (cover); +dest(Q,Location) (cover) -exists Location. at(taxi,Location) & at(P,Location)
- target `terminated`: +exists Location. at(taxi,Location) & at(Q,Location) (derived tie); +exists Location. at(taxi,Location) & at(P,Location) (derived tie); +at(P,Location) (cover); +at(taxi,Location) (cover); +dest(Q,Location) (cover) -exists Location. at(taxi,Location) & at(P,Location)

edges: 8; kept: at(P,Location), at(Q,Location), at(taxi,Location), dest(Q,Location), exists Location. at(taxi,Location) & at(Q,Location); abstract states: 1543; targets with conflicts: none

## Round 2
- target `at(P,Location)`: +at(P,Location) (singleton); +exists Location. at(taxi,Location) & at(P,Location) (derived tie)
- target `at(Q,Location)`: +at(Q,Location) (singleton); +exists Location. at(taxi,Location) & at(Q,Location) (derived tie); +at(taxi,Location) (cover); +at(P,Location) (cover); +dest(Q,Location) (cover) -exists Location. at(taxi,Location) & at(Q,Location); -at(P,Location)
- target `at(taxi,Location)`: +at(taxi,Location) (singleton)
- target `dest(Q,Location)`: +dest(Q,Location) (singleton)

edges: 15; kept: at(P,Location), at(Q,Location), at(taxi,Location), dest(Q,Location), exists Location. at(taxi,Location) & at(P,Location), exists Location. at(taxi,Location) & at(Q,Location); abstract states: 1543; targets with conflicts: none

## Round 3

edges: 15; kept: at(P,Location), at(Q,Location), at(taxi,Location), dest(Q,Location), exists Location. at(taxi,Location) & at(P,Location), exists Location. at(taxi,Location) & at(Q,Location); abstract states: 1543; targets with conflicts: none

no counterexample left: True
