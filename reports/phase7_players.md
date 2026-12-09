# Phase 7: Player Pressure Analysis (Batters & Bowlers)

- **Eligibility rule (career):** >= 150 Low/Med balls AND >= 150 High/Extreme balls (85 batters, 111 bowlers qualified).
- **Eligibility rule (YoY repeatability):** >= 60 Low/Med balls AND >= 30 High/Extreme balls in consecutive seasons ($t$ and $t+1$).

## 1. Top 10 Clutch Batters

| Rank | Batter | Low SR | High SR | SR Diff | High Avg | Stability (0-100) | Clutch Score |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Tilak Varma | 134.9 | 190.0 | +55.1 | 54.4 | 92.8 | 2.46 |
| 2 | AB de Villiers | 147.3 | 187.7 | +40.4 | 34.5 | 56.8 | 1.81 |
| 3 | MA Agarwal | 130.2 | 174.5 | +44.3 | 53.4 | 75.9 | 1.79 |
| 4 | KS Williamson | 120.7 | 173.0 | +52.2 | 39.3 | 82.4 | 1.68 |
| 5 | CH Gayle | 148.6 | 157.5 | +9.0 | 120.5 | 52.3 | 1.63 |
| 6 | SV Samson | 139.1 | 176.5 | +37.4 | 36.0 | 61.6 | 1.45 |
| 7 | RK Singh | 134.7 | 169.7 | +35.0 | 43.4 | 65.1 | 1.32 |
| 8 | T Stubbs | 139.7 | 170.7 | +31.0 | 41.3 | 56.6 | 1.24 |
| 9 | Dhruv Jurel | 149.2 | 174.2 | +25.0 | 30.0 | 48.5 | 1.06 |
| 10 | DA Miller | 131.7 | 165.9 | +34.3 | 30.9 | 56.9 | 1.01 |

## 2. Top 10 Clutch Bowlers

| Rank | Bowler | Low Econ | High Econ | Econ Diff | High Dot% | Stability (0-100) | Clutch Score |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | S Nadeem | 7.79 | 5.72 | -2.06 | 43.4% | 82.5 | 1.49 |
| 2 | Harshit Rana | 10.06 | 7.68 | -2.38 | 45.3% | 80.2 | 1.38 |
| 3 | S Sreesanth | 8.40 | 6.98 | -1.43 | 52.5% | 79.4 | 1.27 |
| 4 | CV Varun | 7.98 | 6.81 | -1.17 | 41.1% | 65.9 | 1.13 |
| 5 | JA Morkel | 8.45 | 6.99 | -1.47 | 37.5% | 69.0 | 1.12 |
| 6 | IK Pathan | 8.03 | 6.63 | -1.39 | 39.9% | 73.5 | 1.08 |
| 7 | CH Morris | 8.31 | 6.96 | -1.35 | 37.3% | 67.7 | 1.07 |
| 8 | RD Chahar | 8.02 | 6.63 | -1.39 | 40.7% | 69.5 | 1.05 |
| 9 | Harbhajan Singh | 7.21 | 6.38 | -0.83 | 42.2% | 64.5 | 1.04 |
| 10 | VR Aaron | 9.34 | 7.28 | -2.06 | 44.8% | 80.4 | 1.00 |

## 3. Season-to-Season Repeatability (Does Clutch Performance Repeat?)

| Role | Metric | Season Pairs | Pearson r | p-value | Spearman ρ | p-value |
|---|---|---:|---:|---:|---:|---:|
| Batter | Baseline Low-Pressure SR | 130 | 0.3812 | 0.0000 | 0.3454 | 0.0001 |
| Batter | High-Pressure SR | 130 | 0.0790 | 0.3713 | 0.0672 | 0.4476 |
| Batter | Clutch SR Diff (High - Low) | 130 | 0.1087 | 0.2182 | 0.1111 | 0.2084 |
| Bowler | Baseline Low-Pressure Econ | 313 | 0.4987 | 0.0000 | 0.4719 | 0.0000 |
| Bowler | High-Pressure Econ | 313 | 0.2784 | 0.0000 | 0.2985 | 0.0000 |
| Bowler | Clutch Econ Diff (High - Low) | 313 | 0.0985 | 0.0818 | 0.1130 | 0.0458 |