# plain lifted TRIM: boxworld pick_key, seed 0, start empty, 15000 rows

Candidate columns (15): at(agent,Location), at(Lock,Location), color(Lock,Sensed), open(Lock), neighbor(Dir,Lock), neighbor(Dir,Sensed), direction(Lock,Dir), agent-at(Sensed), at(K,Location), color(K,Sensed), inside(Lock,K), locked(K), own(K), neighbor(Dir,K), direction(K,Dir)

## Round 0 (start)
edges: 0; kept: -; abstract states: 1; targets with conflicts: reward, terminated

## Round 1
- target `reward`: +at(K,Location) (cover); +neighbor(Dir,K) (cover) -at(K,Location)
- target `terminated`: +at(K,Location) (cover); +neighbor(Dir,K) (cover) -at(K,Location)

edges: 2; kept: neighbor(Dir,K); abstract states: 9; targets with conflicts: neighbor(Dir,K)

## Round 2
- target `neighbor(Dir,K)`: +at(agent,Location) (singleton); +at(K,Location) (singleton)

edges: 4; kept: at(K,Location), at(agent,Location), neighbor(Dir,K); abstract states: 1127; targets with conflicts: at(agent,Location), neighbor(Dir,K)

## Round 3
- target `at(K,Location)`: +at(K,Location) (singleton); +neighbor(Dir,K) (cover)
- target `at(agent,Location)`: +at(agent,Location) (singleton)

edges: 7; kept: at(K,Location), at(agent,Location), neighbor(Dir,K); abstract states: 1127; targets with conflicts: at(agent,Location), neighbor(Dir,K)

## Round 4

edges: 7; kept: at(K,Location), at(agent,Location), neighbor(Dir,K); abstract states: 1127; targets with conflicts: at(agent,Location), neighbor(Dir,K)

no counterexample left: False
