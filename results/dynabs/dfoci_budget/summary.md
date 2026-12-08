# D-FOCI sample budget, Taxi (fitted schedule per budget, 5k-step evaluations)

## Identity check: loop fitted final training vs D-FOCI 100k, same seed

- 1b p2 3000: identical
- 1b p2 3001: identical
- 1b p2 3002: identical
- 1b p2 3003: identical
- 1b p2 3004: identical
- 1b p3 3000: identical
- 1b p3 3001: identical
- 1b p3 3002: identical
- 1b p3 3003: identical
- 1b p3 3004: identical
- 1g p2 3000: identical
- 1g p2 3001: identical
- 1g p2 3002: identical
- 1g p2 3003: identical
- 1g p2 3004: identical
- 1g p3 3000: identical
- 1g p3 3001: identical
- 1g p3 3002: identical
- 1g p3 3003: identical
- 1g p3 3004: identical

## Ratio loop / D-FOCI (same success), median (min-max) per condition

| condition | passengers | runs | loop total steps, median | ratio median (min-max) | no D-FOCI budget reaches it |
|---|---|---|---|---|---|
| 1b | 2 | 10 | 500,721 | 5.005 (5.0-6.68) | 0 |
| 1b | 3 | 10 | 500,436 | 5.01 (5.0-6.67) | 0 |
| 1c | 2 | 10 | 300,616 | 3.005 (3.0-4.01) | 0 |
| 1c | 3 | 10 | 300,234 | 3.005 (3.0-4.01) | 0 |
| 1d | 2 | 10 | 300,616 | 3.005 (3.0-4.01) | 0 |
| 1d | 3 | 10 | 300,234 | 3.005 (3.0-4.01) | 0 |
| 1g | 2 | 10 | 300,616 | 3.005 (3.0-4.01) | 0 |
| 1g | 3 | 10 | 300,234 | 3.005 (3.0-4.01) | 0 |
