# Presentation Outline (12 Slides) — Pressure-Based IPL Performance Analytics

1. **Title & Motivation** — *Why Raw Averages Lie*: 30 off 15 when cruising vs 30 off 15 at 13 RPO needed; project objective and scope disclaimer (situational pressure, not mental state).
2. **Literature Review & Research Gap** — Shah & Shah (2014), Bhattacharjee & Lemmer (2016), Markov/ML models; 4 gaps addressed (1st-innings par pressure, weight sensitivity, temporal calibration, repeatability & cross-league check).
3. **Data & Cleaning Pipeline (Cricsheet ODC-By)** — 1,243 IPL matches, 295,557 regular deliveries (2008–2026), team/venue/player-ID standardization, 23 DLS matches, 34 super overs separated, wides/no-balls laws.
4. **Exploratory Insights** — Phase × Innings chart (`eda_phase_innings.png`), 2008–2026 scoring surge from 150.3 to 195.7 (`eda_season_trends.png`), venue extremes (`eda_top_venues.png`).
5. **Strict Pre-Ball Feature Engineering** — Zero-leakage design: shifted state, expanding empirical-Bayes prior venue par, rolling 10-match prior player form, partnership, dot streaks.
6. **0–100 Pressure Index & Validation** — Formula for Innings 1 & 2, zones (`Low/Medium/High/Extreme`), empirical wicket spike (4.17% → 9.67%), and weight sensitivity ($\rho = 0.88\text{–}0.97$).
7. **Win Probability Models & Calibration** — Temporal split (2008–2022 train, 2023 val, 2024–2026 test). Why Logistic Regression beat RF/XGBoost (**LogLoss 0.5179, AUC 0.8155; Inn2 AUC 0.9149**) under scoring inflation.
8. **Batter & Bowler Clutch Rankings + Repeatability** — Top 10 batters & bowlers (`min 150 Low + 150 High balls`), Stability Score, and YoY correlation ($r=0.278$ bowler HP econ vs $r=0.109$ batter clutch diff).
9. **K-Means Player Archetypes & Pace/Spin Matchups** — 4 Batter & 4 Bowler types (`adv_player_clusters.png`); Spin squeeze under pressure (`adv_pace_spin_matchups.png`, 99.26% metadata coverage).
10. **Dot-Ball Momentum & Match Turning Points** — Myth-busting matched momentum result (`OR = 0.972`, scoring freeze vs wicket spike) + ball-by-ball Turning Points (`adv_turning_points.png`).
11. **Cross-League Validation (BBL) & Live Tools** — Zero-shot transfer on 662 BBL matches (**AUC 0.8044, LogLoss 0.5270**); live demo screenshots of 7-page Power BI design & Streamlit app.
12. **Limitations, Contributions & Future Work** — Situational vs psychological boundary, Impact Player/dew unobserved factors, future Bayesian hierarchical player priors.
