# Phase 5: Pressure Index (0–100) & Sensitivity Analysis

## 1. Transparent Formula Design
- **1st Innings (Par-Anchored):** `PI = 100 * (0.35 * PaceDeficit + 0.30 * WicketDepletion + 0.20 * DotBallSqueeze + 0.15 * StageImportance)`
- **2nd Innings (Target-Anchored):** `PI = 100 * (0.40 * RRR_Difficulty + 0.30 * WicketDepletion + 0.15 * DotBallSqueeze + 0.15 * CrunchImportance)`
- **Labels:** `Low` [0, 25), `Medium` [25, 50), `High` [50, 75), `Extreme` [75, 100].

## 2. Empirical Validation Across Pressure Zones

| Zone | Deliveries | Run Rate | Wickets / 100 Balls | Dot % |
|---|---:|---:|---:|---:|
| Low | 117,250 | 8.47 | 4.17 | 36.6% |
| Medium | 122,449 | 8.45 | 5.04 | 34.7% |
| High | 45,893 | 8.72 | 7.03 | 33.8% |
| Extreme | 9,965 | 7.43 | 9.67 | 42.6% |

## 3. Weight Sensitivity Analysis (vs. Baseline Rankings, min 250 HP balls)

| Scheme | Batter Spearman ρ | Batter Top-10 Overlap | Bowler Spearman ρ | Bowler Top-10 Overlap |
|---|---:|---:|---:|---:|
| Baseline | 1.0000 | 10/10 | 1.0000 | 10/10 |
| Pace_RRR_Heavy | 0.9586 | 9/10 | 0.9444 | 7/10 |
| Wicket_Heavy | 0.9374 | 8/10 | 0.9665 | 8/10 |
| Momentum_Heavy | 0.8777 | 8/10 | 0.9303 | 6/10 |
| Crunch_Stage_Heavy | 0.9177 | 7/10 | 0.9582 | 8/10 |