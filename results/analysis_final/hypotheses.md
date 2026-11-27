# Hypothesis check (collision rate, no shield unless stated)

## H1: a policy trained at one density gets worse on unseen densities

- dqn_low: 0.017 at its own density, 0.443 on the others (difference +0.427)
- dqn_medium: 0.027 at its own density, 0.133 on the others (difference +0.107)
- dqn_heavy: 0.090 at its own density, 0.025 on the others (difference -0.065)

## H2: randomized density training reduces that drop

- dqn_random: mean 0.082, worst density 0.210
- fixed-density agents: mean 0.149, average worst density 0.348

## H3: the shield lowers collisions but costs speed

dqn_medium (averaged over the three test densities):

```
     collision   speed  steps_changed
tau                                  
0.0      0.098  26.139          0.000
1.0      0.092  26.082          0.161
1.5      0.078  26.054          0.268
2.0      0.073  26.009          0.332
```

dqn_random (averaged over the three test densities):

```
     collision   speed  steps_changed
tau                                  
0.0      0.082  26.872          0.000
1.0      0.071  26.842          0.170
1.5      0.054  26.818          0.317
2.0      0.049  26.791          0.374
```

idm_mobil (averaged over the three test densities):

```
     collision   speed  steps_changed
tau                                  
0.0       0.05  22.789            0.0
1.0       0.05  22.789            0.0
1.5       0.05  22.789            0.0
2.0       0.05  22.789            0.0
```
