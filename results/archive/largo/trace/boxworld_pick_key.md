# TRIM: boxworld pick_key, seed 0, start empty, 15000 rows

Candidate columns (36): at(agent,Location), at(Lock,Location), color(Lock,Sensed), open(Lock), neighbor(Dir,Lock), neighbor(Dir,Sensed), direction(Lock,Dir), agent-at(Sensed), at(K,Location), color(K,Sensed), inside(Lock,K), locked(K), own(K), neighbor(Dir,K), direction(K,Dir), at(Q,Location), color(Q,Sensed), inside(Lock,Q), locked(Q), own(Q), neighbor(Dir,Q), direction(Q,Dir), exists Location. at(agent,Location) & at(K,Location), exists Location. at(agent,Location) & at(Q,Location), exists Lock. open(Lock) & inside(Lock,K), exists Lock. open(Lock) & inside(Lock,Q), exists Sensed. agent-at(Sensed) & color(K,Sensed), exists Sensed. agent-at(Sensed) & color(Q,Sensed), exists Location. at(K,Location) & at(Q,Location), exists Sensed. color(K,Sensed) & color(Q,Sensed), exists Lock. inside(Lock,K) & inside(Lock,Q), exists Dir. neighbor(Dir,K) & direction(K,Dir), exists Dir. neighbor(Dir,K) & neighbor(Dir,Q), exists Dir. neighbor(Dir,K) & direction(Q,Dir), exists Dir. direction(K,Dir) & neighbor(Dir,Q), exists Dir. direction(K,Dir) & direction(Q,Dir)

## Round 0 (start)
edges: 0; kept: -; abstract states: 1; targets with conflicts: reward, terminated

## Round 1
- target `reward`: +at(K,Location) (cover); +neighbor(Dir,K) (cover) -at(K,Location)
- target `terminated`: +at(K,Location) (cover); +neighbor(Dir,K) (cover) -at(K,Location)

edges: 2; kept: neighbor(Dir,K); abstract states: 9; targets with conflicts: neighbor(Dir,K)

## Round 2
- target `neighbor(Dir,K)`: +at(agent,Location) (singleton); +at(K,Location) (singleton); +neighbor(Dir,Sensed) (cover)

edges: 5; kept: at(K,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed); abstract states: 2090; targets with conflicts: neighbor(Dir,Sensed)

## Round 3
- target `at(K,Location)`: +at(K,Location) (singleton); +neighbor(Dir,K) (cover)
- target `at(agent,Location)`: +at(agent,Location) (singleton); +at(K,Location) (cover); +neighbor(Dir,Sensed) (cover)
- target `neighbor(Dir,Sensed)`: +at(agent,Location) (singleton); +at(K,Location) (singleton); +at(Lock,Location) (cover)

edges: 13; kept: at(K,Location), at(Lock,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed); abstract states: 3588; targets with conflicts: none

## Round 4
- target `at(Lock,Location)`: +at(Lock,Location) (singleton)

edges: 14; kept: at(K,Location), at(Lock,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed); abstract states: 3588; targets with conflicts: none

## Round 5

edges: 14; kept: at(K,Location), at(Lock,Location), at(agent,Location), neighbor(Dir,K), neighbor(Dir,Sensed); abstract states: 3588; targets with conflicts: none

no counterexample left: True
