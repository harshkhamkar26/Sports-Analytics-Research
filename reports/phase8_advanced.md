# Phase 8: Advanced Analytics Summary

## 8a. K-Means Player Archetypes (k=4)
- **Batter Silhouette Scores (k=3,4,5):** {3: 0.2344, 4: 0.2738, 5: 0.2806}
- **Bowler Silhouette Scores (k=3,4,5):** {3: 0.2192, 4: 0.2227, 5: 0.2198}
- Archetypes exported to `data/processed/cluster_batters.csv` and `cluster_bowlers.csv`.

## 8b. Pace vs Spin Matchups Under Pressure
- **Source:** mavaali/cricket-mcp player_meta.csv (compiled from ESPNCricinfo via cricketdata, matched by cricsheet_id)
- **Legal Ball Coverage:** 99.26%

## 8c. Dot-Ball Momentum Effect
- **Adjusted Odds Ratio per consecutive dot ball (controlling for innings, phase, balls/wickets left, Pressure Index, batter/bowler form):** 0.9722

## 8d. Match Turning Points
- Showcase matches plotted in `reports/figures/adv_turning_points.png` and top 200 turning-point balls exported.

## 8e. Cross-League Generalization (Big Bash League, BBL)
- **BBL Dataset:** 662 matches, 153,205 deliveries
- **Overall Run Rate:** IPL 8.47 vs BBL 8.14
- **Zero-Shot IPL Model Performance on BBL:** Pooled LogLoss = 0.527, Brier = 0.1797, ROC-AUC = 0.8044 (Inn1 AUC = 0.6882, Inn2 AUC = 0.8957)