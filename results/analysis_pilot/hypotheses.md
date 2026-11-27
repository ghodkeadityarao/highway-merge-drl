# Hypothesis check (collision rate, no shield unless stated)

## H1: a policy trained at one density gets worse on unseen densities

- dqn_low: 0.000 at its own density, 0.633 on the others (difference +0.633)
- dqn_medium: 0.067 at its own density, 0.117 on the others (difference +0.050)
- dqn_heavy: 0.133 at its own density, 0.067 on the others (difference -0.067)

## H2: randomized density training reduces that drop

- dqn_random: mean 0.122, worst density 0.233
- fixed-density agents: mean 0.204, average worst density 0.389

## H3: the shield lowers collisions but costs speed

dqn_medium (averaged over the three test densities):

```
     collision   speed  steps_changed
tau                                  
0.0      0.100  26.685          0.000
1.0      0.100  26.681          0.111
1.5      0.078  26.610          0.233
2.0      0.056  26.488          0.289
```

dqn_random (averaged over the three test densities):

```
     collision   speed  steps_changed
tau                                  
0.0      0.122  26.456          0.000
1.0      0.122  26.436          0.156
1.5      0.089  26.421          0.278
2.0      0.089  26.419          0.333
```

idm_mobil (averaged over the three test densities):

```
     collision   speed  steps_changed
tau                                  
0.0      0.044  22.654            0.0
1.0      0.044  22.654            0.0
1.5      0.044  22.654            0.0
2.0      0.044  22.654            0.0
```
