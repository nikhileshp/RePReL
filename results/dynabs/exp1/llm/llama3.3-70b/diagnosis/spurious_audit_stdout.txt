# 1d spurious-edge audit (Grabber, Taxi)

Totals over the 10 seeds of each setting. See the docstring for definitions.

| setting | spurious edges left | into a variable never kept | not tried | counted as supported | test failed |
|---|---|---|---|---|---|
| grabber | 56 | 56 | 36 | 20 | 0 |
| taxi_p1 | 42 | 42 | 42 | 0 | 0 |
| taxi_p2 | 46 | 46 | 46 | 0 | 0 |
| taxi_p3 | 46 | 46 | 46 | 0 | 0 |

Most common edges, grabber (operator: edge: reason, target never kept?, runs):

- get: held(X) -> held(X): not tried, never kept (10)
- put: at(X,Pos) -> at(X,Pos): not tried, never kept (10)
- put: at(m1,Pos) -> at(m1,Pos): not tried, never kept (10)
- put: held(X) -> held(X): counted as supported, never kept (10)
- put: stored(X) -> stored(X): counted as supported, never kept (10)
- get: at(m1,Pos) -> at(m1,Pos): not tried, never kept (3)
- get: stored(X) -> stored(X): not tried, never kept (3)

Most common edges, taxi (operator: edge: reason, target never kept?, runs):

- drop: delivered(P) -> delivered(P): not tried, never kept (30)
- drop: in(P,taxi) -> delivered(P): not tried, never kept (30)
- drop: in(P,taxi) -> in(P,taxi): not tried, never kept (30)
- pickup: delivered(P) -> delivered(P): not tried, never kept (26)
- pickup: dest(P,Location) -> delivered(P): not tried, never kept (18)
