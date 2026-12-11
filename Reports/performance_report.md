# ErgoMotion — Model Performance Report

Dataset: UCI-HAR (raw inertial signals) · 7352 train / 2947 test windows (subject-disjoint) · 45 features

| Model | Test accuracy | Macro F1 | CV accuracy (mean ± sd) | Train s | Inference µs |
|---|---|---|---|---|---|
| RF · CoreML | 0.962 | 0.946 | – | 24.4 | 103.1 |
| LR · CoreML | 0.946 | 0.927 | – | 1.1 | 60.8 |
| RF · Swift | 0.961 | 0.945 | 0.980 ± 0.003 | 0.6 | 4.8 |
| LR · Swift | 0.929 | 0.904 | 0.956 ± 0.007 | 0.5 | 0.3 |

Random-forest out-of-bag accuracy: 0.982

## RF · CoreML

| Class | Precision | Recall | F1 | n |
|---|---|---|---|---|
| active | 1.000 | 1.000 | 1.000 | 1387 |
| sitting | 0.947 | 0.943 | 0.945 | 1028 |
| standing | 0.890 | 0.898 | 0.894 | 532 |

Confusion (rows = actual): [1387, 0, 0] [0, 969, 59] [0, 54, 478]

## LR · CoreML

| Class | Precision | Recall | F1 | n |
|---|---|---|---|---|
| active | 0.999 | 1.000 | 1.000 | 1387 |
| sitting | 0.966 | 0.876 | 0.919 | 1028 |
| standing | 0.797 | 0.938 | 0.862 | 532 |

Confusion (rows = actual): [1387, 0, 0] [0, 901, 127] [1, 32, 499]

## RF · Swift

| Class | Precision | Recall | F1 | n |
|---|---|---|---|---|
| active | 1.000 | 1.000 | 1.000 | 1387 |
| sitting | 0.942 | 0.946 | 0.944 | 1028 |
| standing | 0.894 | 0.887 | 0.891 | 532 |

Confusion (rows = actual): [1387, 0, 0] [0, 972, 56] [0, 60, 472]

## LR · Swift

| Class | Precision | Recall | F1 | n |
|---|---|---|---|---|
| active | 0.998 | 1.000 | 0.999 | 1387 |
| sitting | 0.927 | 0.865 | 0.895 | 1028 |
| standing | 0.773 | 0.868 | 0.818 | 532 |

Confusion (rows = actual): [1387, 0, 0] [3, 889, 136] [0, 70, 462]

## Top features (Gini importance)

- gravity_y_mean: 0.119
- bodyAccJerkMag_energy: 0.090
- bodyAccJerkMag_mean: 0.083
- bodyAccJerkMag_std: 0.069
- bodyAcc_x_std: 0.054
- gyro_y_mad: 0.053
- gyroJerkMag_mean: 0.052
- gravity_z_mean: 0.046
- bodyAccJerkMag_iqr: 0.045
- gravity_x_mean: 0.044
- gravity_tiltAngle: 0.042
- gyroJerkMag_energy: 0.032
- gyro_y_std: 0.028
- gyro_x_mad: 0.023
- gyroMag_energy: 0.021

## McNemar (RF · CoreML vs LR · CoreML)

b = 91, c = 44, χ² = 15.674, p = 7.52e-05 → significant at α = 0.05

## McNemar (RF · Swift vs LR · Swift)

b = 116, c = 23, χ² = 60.892, p = 6.03e-15 → significant at α = 0.05
