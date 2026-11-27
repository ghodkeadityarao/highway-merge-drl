# Hypothesis check (collision rate, no shield unless stated)

## H1: a policy trained at one density gets worse on unseen densities

'easier' = test levels with fewer vehicles than the training level, 'harder' = more vehicles.

- dqn_low: 0.017 at its own density, 0.555 on the others (difference +0.538); harder levels 0.555
- dqn_medium: 0.027 at its own density, 0.234 on the others (difference +0.207); easier levels 0.007; harder levels 0.310
- dqn_busy: 0.050 at its own density, 0.156 on the others (difference +0.106); easier levels 0.015; harder levels 0.297
- dqn_heavy: 0.090 at its own density, 0.103 on the others (difference +0.013); easier levels 0.024; harder levels 0.337
- dqn_extreme: 0.203 at its own density, 0.021 on the others (difference -0.182); easier levels 0.021

## H2: randomized density training reduces that drop

- fixed-density agents: mean 0.186, average worst density 0.506
- dqn_random: mean 0.145, worst density 0.473
- dqn_randomwide: mean 0.099, worst density 0.323
- dqn_randomheavy: mean 0.140, worst density 0.443

## H3: the shield lowers collisions but costs speed

dqn_medium (averaged over the test densities):

```
     collision   speed  steps_changed
tau                                  
0.0      0.193  25.347          0.000
1.0      0.186  25.290          0.193
1.5      0.169  25.239          0.300
2.0      0.159  25.158          0.391
2.5      0.151  25.078          0.554
3.0      0.143  24.976          0.706
```

dqn_heavy (averaged over the test densities):

```
     collision   speed  steps_changed
tau                                  
0.0      0.100  25.624          0.000
1.0      0.091  25.607          0.157
1.5      0.085  25.599          0.246
2.0      0.084  25.584          0.317
2.5      0.082  25.563          0.403
3.0      0.080  25.526          0.485
```

dqn_random (averaged over the test densities):

```
     collision   speed  steps_changed
tau                                  
0.0      0.145  25.448          0.000
1.0      0.127  25.428          0.193
1.5      0.115  25.420          0.268
2.0      0.113  25.377          0.342
2.5      0.113  25.344          0.457
3.0      0.112  25.279          0.551
```

idm_mobil (averaged over the test densities):

```
     collision   speed  steps_changed
tau                                  
0.0      0.134  22.152            0.0
1.0      0.134  22.152            0.0
1.5      0.134  22.152            0.0
2.0      0.134  22.152            0.0
2.5      0.134  22.152            0.0
3.0      0.134  22.152            0.0
```
