# Density sweep (shield off)

Collision rate by traffic region. Trained range of the DQN agents: 4..13 vehicles.

| method | below range | inside range (seed min-max) | beyond range | worst count | speed |
|---|---|---|---|---|---|
| random | 0.140 | 0.510 | 0.976 | 16 | 26.1 |
| idm_mobil | 0.000 | 0.028 | 0.532 | 18 | 22.1 |
| dqn_low | 0.007 | 0.261 (0.200-0.298) | 0.916 | 17 | 26.9 |
| dqn_medium | 0.013 | 0.075 (0.036-0.104) | 0.661 | 18 | 25.4 |
| dqn_busy | 0.020 | 0.047 (0.024-0.062) | 0.485 | 18 | 25.9 |
| dqn_heavy | 0.013 | 0.039 (0.026-0.062) | 0.357 | 18 | 25.5 |
| dqn_extreme | 0.027 | 0.021 (0.018-0.028) | 0.245 | 18 | 24.5 |
| dqn_random | 0.007 | 0.060 (0.038-0.086) | 0.480 | 18 | 25.4 |
| dqn_randomwide | 0.007 | 0.035 (0.010-0.050) | 0.375 | 18 | 25.2 |
| dqn_randomheavy | 0.000 | 0.057 (0.018-0.104) | 0.473 | 18 | 24.9 |

Reading guide: H1 says the fixed-density agents get worse away from their training density, so look at the curve of each dqn_low / dqn_medium / dqn_heavy. H2 says randomized training reduces the drop; compare dqn_random, dqn_randomwide and dqn_randomheavy with dqn_heavy, especially in the 'beyond range' column.
