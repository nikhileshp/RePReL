# plain lifted TRIM: taxi pickup, seed 0, start empty, 15000 rows

Candidate columns (6): at(taxi,Location), at(P,Location), in(P,taxi), dest(P,Location), delivered(P), wall(Location,Dir)

## Round 0 (start)
edges: 0; kept: -; abstract states: 1; targets with conflicts: reward, terminated

## Round 1
- target `reward`: +at(taxi,Location) (singleton); +at(P,Location) (singleton)
- target `terminated`: +at(taxi,Location) (singleton); +at(P,Location) (singleton)

edges: 4; kept: at(P,Location), at(taxi,Location); abstract states: 220; targets with conflicts: reward, terminated

## Round 2
- target `at(P,Location)`: +at(P,Location) (singleton); +at(taxi,Location) (singleton)
- target `at(taxi,Location)`: +at(taxi,Location) (singleton)

edges: 7; kept: at(P,Location), at(taxi,Location); abstract states: 220; targets with conflicts: reward, terminated

## Round 3

edges: 7; kept: at(P,Location), at(taxi,Location); abstract states: 220; targets with conflicts: reward, terminated

no counterexample left: False
