# Replay of winter 2023-24

Written by `uv run python -m manul_ml.replay`. Don't edit by hand.

Each forecast comes from a model trained only on winters up to 2023, as it could have been on the day it was issued.

## Issued nov

### Scores

| label | rows | dzud_share | auc | brier | caught_top20 |
| --- | --- | --- | --- | --- | --- |
| dzud | 336 | 0.301 | 0.479 | 0.254 | 0.109 |
| dzud_deaths | 336 | 0.506 | 0.480 | 0.397 | 0.165 |

### The flagged fifth and the rest

| group | soums | mean_risk | dzud_share | mean_deaths |
| --- | --- | --- | --- | --- |
| flagged fifth | 68 | 0.360 | 0.162 | 0.067 |
| the rest | 271 | 0.100 | 0.336 | 0.130 |

### By aimag, worst hit first

| aimag | soums | mean_risk | flagged | dzud_share | mean_deaths |
| --- | --- | --- | --- | --- | --- |
| Sukhbaatar | 13 | 0.090 | 0 | 0.923 | 0.368 |
| Govisumber | 3 | 0.085 | 0 | 1.000 | 0.340 |
| Khentii | 18 | 0.121 | 0 | 0.611 | 0.309 |
| Dornogovi | 14 | 0.292 | 3 | 0.857 | 0.286 |
| Arkhangai | 19 | 0.080 | 0 | 0.526 | 0.190 |
| Dundgovi | 15 | 0.045 | 0 | 0.533 | 0.142 |
| Bulgan | 16 | 0.029 | 0 | 0.312 | 0.134 |
| Dornod | 14 | 0.151 | 0 | 0.571 | 0.129 |
| Tuv | 27 | 0.030 | 0 | 0.370 | 0.118 |
| Uvs | 19 | 0.252 | 6 | 0.211 | 0.093 |
| Zavkhan | 24 | 0.193 | 7 | 0.167 | 0.085 |
| Bayankhongor | 20 | 0.241 | 8 | 0.250 | 0.082 |
| Khuvsgul | 23 | 0.088 | 0 | 0.087 | 0.077 |
| Ulaanbaatar | 9 | 0.042 | 0 | 0.000 | 0.058 |
| Bayan-Ulgii | 13 | 0.317 | 11 | 0.077 | 0.046 |
| Orkhon | 2 | 0.042 | 0 | 0.000 | 0.044 |
| Umnugovi | 15 | 0.354 | 13 | 0.200 | 0.044 |
| Govi-Altai | 18 | 0.274 | 7 | 0.111 | 0.039 |
| Selenge | 17 | 0.034 | 0 | 0.059 | 0.036 |
| Darkhan-Uul | 4 | 0.016 | 0 | 0.000 | 0.029 |
| Khovd | 17 | 0.327 | 13 | 0.000 | 0.025 |
| Uvurkhangai | 19 | 0.059 | 0 | 0.000 | 0.021 |

## Issued dec

### Scores

| label | rows | dzud_share | auc | brier | caught_top20 |
| --- | --- | --- | --- | --- | --- |
| dzud | 336 | 0.301 | 0.560 | 0.240 | 0.188 |
| dzud_deaths | 336 | 0.506 | 0.546 | 0.361 | 0.200 |

### The flagged fifth and the rest

| group | soums | mean_risk | dzud_share | mean_deaths |
| --- | --- | --- | --- | --- |
| flagged fifth | 68 | 0.479 | 0.279 | 0.121 |
| the rest | 271 | 0.135 | 0.306 | 0.116 |

### By aimag, worst hit first

| aimag | soums | mean_risk | flagged | dzud_share | mean_deaths |
| --- | --- | --- | --- | --- | --- |
| Sukhbaatar | 13 | 0.178 | 0 | 0.923 | 0.368 |
| Govisumber | 3 | 0.169 | 0 | 1.000 | 0.340 |
| Khentii | 18 | 0.212 | 2 | 0.611 | 0.309 |
| Dornogovi | 14 | 0.384 | 6 | 0.857 | 0.286 |
| Arkhangai | 19 | 0.112 | 0 | 0.526 | 0.190 |
| Dundgovi | 15 | 0.060 | 0 | 0.533 | 0.142 |
| Bulgan | 16 | 0.028 | 0 | 0.312 | 0.134 |
| Dornod | 14 | 0.271 | 1 | 0.571 | 0.129 |
| Tuv | 27 | 0.040 | 0 | 0.370 | 0.118 |
| Uvs | 19 | 0.341 | 10 | 0.211 | 0.093 |
| Zavkhan | 24 | 0.273 | 8 | 0.167 | 0.085 |
| Bayankhongor | 20 | 0.291 | 4 | 0.250 | 0.082 |
| Khuvsgul | 23 | 0.076 | 0 | 0.087 | 0.077 |
| Ulaanbaatar | 9 | 0.053 | 0 | 0.000 | 0.058 |
| Bayan-Ulgii | 13 | 0.519 | 12 | 0.077 | 0.046 |
| Orkhon | 2 | 0.027 | 0 | 0.000 | 0.044 |
| Umnugovi | 15 | 0.362 | 5 | 0.200 | 0.044 |
| Govi-Altai | 18 | 0.349 | 7 | 0.111 | 0.039 |
| Selenge | 17 | 0.033 | 0 | 0.059 | 0.036 |
| Darkhan-Uul | 4 | 0.014 | 0 | 0.000 | 0.029 |
| Khovd | 17 | 0.427 | 13 | 0.000 | 0.025 |
| Uvurkhangai | 19 | 0.071 | 0 | 0.000 | 0.021 |

## Issued jan

### Scores

| label | rows | dzud_share | auc | brier | caught_top20 |
| --- | --- | --- | --- | --- | --- |
| dzud | 336 | 0.301 | 0.608 | 0.225 | 0.248 |
| dzud_deaths | 336 | 0.506 | 0.583 | 0.311 | 0.241 |

### The flagged fifth and the rest

| group | soums | mean_risk | dzud_share | mean_deaths |
| --- | --- | --- | --- | --- |
| flagged fifth | 68 | 0.624 | 0.368 | 0.159 |
| the rest | 271 | 0.208 | 0.284 | 0.107 |

### By aimag, worst hit first

| aimag | soums | mean_risk | flagged | dzud_share | mean_deaths |
| --- | --- | --- | --- | --- | --- |
| Sukhbaatar | 13 | 0.340 | 1 | 0.923 | 0.368 |
| Govisumber | 3 | 0.340 | 0 | 1.000 | 0.340 |
| Khentii | 18 | 0.360 | 5 | 0.611 | 0.309 |
| Dornogovi | 14 | 0.590 | 10 | 0.857 | 0.286 |
| Arkhangai | 19 | 0.170 | 0 | 0.526 | 0.190 |
| Dundgovi | 15 | 0.143 | 0 | 0.533 | 0.142 |
| Bulgan | 16 | 0.046 | 0 | 0.312 | 0.134 |
| Dornod | 14 | 0.372 | 2 | 0.571 | 0.129 |
| Tuv | 27 | 0.102 | 0 | 0.370 | 0.118 |
| Uvs | 19 | 0.484 | 10 | 0.211 | 0.093 |
| Zavkhan | 24 | 0.368 | 5 | 0.167 | 0.085 |
| Bayankhongor | 20 | 0.355 | 4 | 0.250 | 0.082 |
| Khuvsgul | 23 | 0.147 | 0 | 0.087 | 0.077 |
| Ulaanbaatar | 9 | 0.146 | 0 | 0.000 | 0.058 |
| Bayan-Ulgii | 13 | 0.690 | 12 | 0.077 | 0.046 |
| Orkhon | 2 | 0.044 | 0 | 0.000 | 0.044 |
| Umnugovi | 15 | 0.440 | 5 | 0.200 | 0.044 |
| Govi-Altai | 18 | 0.402 | 6 | 0.111 | 0.039 |
| Selenge | 17 | 0.081 | 0 | 0.059 | 0.036 |
| Darkhan-Uul | 4 | 0.052 | 0 | 0.000 | 0.029 |
| Khovd | 17 | 0.485 | 8 | 0.000 | 0.025 |
| Uvurkhangai | 19 | 0.102 | 0 | 0.000 | 0.021 |
