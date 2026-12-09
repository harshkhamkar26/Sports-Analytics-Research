# Phase 6: Win Probability Modeling & Calibration

## 1. Temporal Split (Zero Future Leakage)
- **Train (2008–2022):** 221,948 deliveries across 932 matches
- **Validation (2023):** 17,745 deliveries across 73 matches
- **Held-Out Test (2024–2026):** 51,059 deliveries across 213 matches

## 2. Model Comparison on Held-Out Test Set (2024–2026)

| Model | Inn 1 LogLoss | Inn 1 AUC | Inn 2 LogLoss | Inn 2 AUC | Pooled LogLoss | Pooled Brier | Pooled AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.6402 | 0.7137 | 0.3855 | 0.9149 | 0.5179 | 0.1755 | 0.8155 |
| RandomForest | 0.6563 | 0.7074 | 0.4211 | 0.9059 | 0.5434 | 0.1844 | 0.7964 |
| XGBoost | 0.6553 | 0.7051 | 0.4220 | 0.9094 | 0.5433 | 0.1847 | 0.7947 |

**Selected Best Models (by Validation Log Loss):** Innings 1 = `XGBoost`, Innings 2 = `LogisticRegression`.

## 3. Diagnostic Plots
- `reports/figures/model_comparison_metrics.png`
- `reports/figures/model_calibration_curve.png`
- `reports/figures/model_feature_importance.png`